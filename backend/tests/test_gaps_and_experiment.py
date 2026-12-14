"""Tests for Phase 5 gap matrix, counter-search, experiment planning, and routes."""

from collections.abc import Iterator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db import (
    Base,
    Claim,
    ClaimRelation,
    Paper,
    ResearchSession,
    SessionPaper,
    get_db,
)
from app.experiment import plan_experiment_for_gap
from app.gaps import ensure_corpus_qualified_wording, find_candidate_gaps
from app.llm import LLMUsage
from app.main import app
from app.schemas import (
    CandidateGapDraft,
    ExperimentPlanDraft,
    GapAnalysisDraft,
    MatrixCellDraft,
    PaperCandidate,
)


def test_ensure_corpus_qualified_wording_removes_overclaims() -> None:
    """Gap wording always states 'not found in the retrieved corpus'."""
    rewritten = ensure_corpus_qualified_wording(
        "Nobody has done Graph Attention evaluation on encrypted QUIC traffic.",
        corpus_size=15,
    )
    assert "nobody has" not in rewritten.lower()
    assert "not found in the retrieved corpus of 15 papers" in rewritten.lower()

    prefixed = ensure_corpus_qualified_wording(
        "Sparse evaluation of multi-hop GNNs under concept drift.",
        corpus_size=15,
    )
    assert prefixed.startswith("Not found in the retrieved corpus of 15 papers:")


def test_gaps_and_experiment_routes_with_counter_search_and_edits(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """Gap matrix filters fake IDs, runs counter-search, and feeds experiment plan."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    def _override_db() -> Iterator[Session]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def _override_settings() -> Settings:
        return Settings(_env_file=None, data_dir=tmp_path)

    with session_factory() as seed_db:
        session = ResearchSession(question="GNNs for encrypted network intrusion")
        seed_db.add(session)
        seed_db.flush()

        p1 = Paper(
            title="E-GraphSAGE IoT",
            normalized_title="e graphsage iot",
            source="both",
            extraction_status="extracted",
        )
        p2 = Paper(
            title="Adversarial GNN NIDS",
            normalized_title="adversarial gnn nids",
            source="openalex",
            extraction_status="extracted",
        )
        seed_db.add_all([p1, p2])
        seed_db.flush()
        seed_db.add_all(
            [
                SessionPaper(session_id=session.id, paper_id=p1.id, rank=1),
                SessionPaper(session_id=session.id, paper_id=p2.id, rank=2),
            ]
        )

        c1 = Claim(
            session_id=session.id,
            paper_id=p1.id,
            page_number=1,
            claim_text="E-GraphSAGE achieves 0.98 F1 on BoT-IoT.",
            claim_type="finding",
            quote="E-GraphSAGE achieves 0.98 F1 on BoT-IoT flow graphs.",
            verified=True,
        )
        c2 = Claim(
            session_id=session.id,
            paper_id=p2.id,
            page_number=4,
            claim_text="Structural edge attacks degrade GNN accuracy.",
            claim_type="limitation",
            quote="Targeted structural edge attacks degrade GNN accuracy sharply.",
            verified=True,
        )
        seed_db.add_all([c1, c2])
        seed_db.flush()

        rel = ClaimRelation(
            session_id=session.id,
            claim_a_id=c1.id,
            claim_b_id=c2.id,
            label="qualifies",
            reason="High clean F1 degrades under structural perturbations.",
            similarity=0.82,
        )
        seed_db.add(rel)
        seed_db.commit()

        session_id = session.id
        p1_id, c1_id, c2_id, rel_id = p1.id, c1.id, c2.id, rel.id

    def _fake_gap_llm(**_kwargs: object) -> tuple[GapAnalysisDraft, LLMUsage]:
        draft = GapAnalysisDraft(
            methods=["GraphSAGE", "Graph Attention (GAT)"],
            datasets=["BoT-IoT", "Encrypted QUIC"],
            observed_cells=[
                MatrixCellDraft(
                    method_name="GraphSAGE",
                    dataset_name="BoT-IoT",
                    paper_ids=[p1_id, 99999],
                    claim_ids=[c1_id, 88888],
                    summary="High clean flow F1.",
                )
            ],
            candidate_gaps=[
                CandidateGapDraft(
                    title="Graph Attention on Encrypted QUIC Traffic",
                    method_name="Graph Attention (GAT)",
                    dataset_name="Encrypted QUIC",
                    description="No evaluation of GAT on encrypted QUIC flows.",
                    why_proposed=(
                        "Empty cell in matrix; corpus only tests unencrypted IoT."
                    ),
                    supporting_claim_ids=[c1_id, c2_id, 77777],
                    supporting_relation_ids=[rel_id],
                    counter_search_query="graph attention encrypted quic intrusion",
                ),
                CandidateGapDraft(
                    title="GraphSAGE under Adversarial Perturbations",
                    method_name="GraphSAGE",
                    dataset_name="Adversarial Flows",
                    description="Never been studied against edge attacks.",
                    why_proposed=(
                        "Qualification tension between clean and attacked flows."
                    ),
                    supporting_claim_ids=[c2_id],
                    supporting_relation_ids=[rel_id],
                    counter_search_query="graphsage adversarial intrusion detection",
                ),
            ],
        )
        usage = LLMUsage(
            model="gemini-3.8-flash",
            cached=False,
            prompt_tokens=500,
            output_tokens=220,
            total_tokens=720,
            latency_seconds=0.4,
        )
        return draft, usage

    def _fake_counter_search(query: str, **_kwargs: object) -> list[PaperCandidate]:
        if "adversarial" in query:
            # Simulates finding an existing paper covering GraphSAGE + Adversarial.
            return [
                PaperCandidate(
                    title="Robust GraphSAGE for Adversarial Intrusion Detection",
                    year=2025,
                    abstract="Evaluates GraphSAGE under adversarial flow attacks.",
                    openalex_id="W777",
                    source="openalex",
                )
            ]
        return []

    def _fake_experiment_llm(
        **_kwargs: object,
    ) -> tuple[ExperimentPlanDraft, LLMUsage]:
        draft = ExperimentPlanDraft(
            hypothesis=(
                "Edge-aware Graph Attention outperforms MLP baselines on encrypted "
                "QUIC metadata graphs under zero-day split."
            ),
            baseline="E-GraphSAGE and Random Forest on flow metadata",
            independent_variables=["GNN architecture (GAT vs GraphSAGE)"],
            dependent_variables=["Macro-F1", "False Positive Rate"],
            control_variables=["Fixed 5-seed split", "Packet-header metadata only"],
            dataset="CESNET-QUIC22 + ToN-IoT encrypted subset",
            metrics=["Macro-F1", "AUROC", "FPR@95TPR"],
            procedure=[
                "1. Construct host-flow graphs from QUIC handshake metadata.",
                "2. Train E-GraphSAGE and GAT baselines across 5 random seeds.",
                "3. Evaluate zero-day generalization and report mean +- std.",
            ],
            expected_outcome="GAT improves macro-F1 over baselines or reveals limit.",
        )
        usage = LLMUsage(
            model="gemini-3.8-flash",
            cached=False,
            prompt_tokens=320,
            output_tokens=180,
            total_tokens=500,
            latency_seconds=0.35,
        )
        return draft, usage

    import app.main as main_module

    monkeypatch.setattr(
        main_module,
        "find_candidate_gaps",
        lambda db, sid, settings, *, include_unverified=False: find_candidate_gaps(
            db,
            sid,
            settings,
            include_unverified=include_unverified,
            llm_fn=_fake_gap_llm,
            openalex_search_fn=_fake_counter_search,
        ),
    )
    monkeypatch.setattr(
        main_module,
        "plan_experiment_for_gap",
        lambda db, sid, settings, *, gap_id=None: plan_experiment_for_gap(
            db,
            sid,
            settings,
            gap_id=gap_id,
            llm_fn=_fake_experiment_llm,
        ),
    )
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = _override_settings

    try:
        with TestClient(app) as client:
            gap_resp = client.post(f"/sessions/{session_id}/gaps")
            assert gap_resp.status_code == 200
            gap_data = gap_resp.json()
            assert gap_data["corpus_size"] == 2
            assert len(gap_data["matrix"]["cells"]) == 4

            # Hallucinated paper/claim IDs stripped from observed matrix cell.
            observed = [c for c in gap_data["matrix"]["cells"] if c["covered"]][0]
            assert observed["paper_ids"] == [p1_id]
            assert observed["claim_ids"] == [c1_id]

            gaps = gap_data["gaps"]
            assert len(gaps) == 2
            assert gaps[0]["status"] == "candidate"
            assert "not found in the retrieved corpus of 2 papers" in (
                gaps[0]["description"].lower()
            )
            assert 77777 not in gaps[0]["supporting_claim_ids"]
            assert gaps[1]["status"] == "weakened_by_counter_search"
            assert gaps[1]["counter_search_result"]["matched_hits_count"] == 1

            # Repeat POST /gaps uses stored DB rows without calling LLM again.
            repeat_gaps = client.post(f"/sessions/{session_id}/gaps").json()
            assert repeat_gaps["cached"] is True

            # Approve gap 0.
            gap0_id = gaps[0]["id"]
            approve_resp = client.patch(
                f"/gaps/{gap0_id}",
                json={"status": "approved"},
            )
            assert approve_resp.status_code == 200
            assert approve_resp.json()["status"] == "approved"

            # Generate experiment plan for approved gap.
            exp_resp = client.post(
                f"/sessions/{session_id}/experiment",
                json={"gap_id": gap0_id},
            )
            assert exp_resp.status_code == 200
            exp = exp_resp.json()
            assert exp["gap_id"] == gap0_id
            assert exp["status"] == "draft"
            assert len(exp["procedure"]) == 3

            # Edit experiment hypothesis -> status becomes 'edited'.
            exp_edit = client.patch(
                f"/experiments/{exp['id']}",
                json={"hypothesis": "Edited falsifiable hypothesis for QUIC GAT."},
            )
            assert exp_edit.status_code == 200
            assert exp_edit.json()["status"] == "edited"
            assert "Edited falsifiable" in exp_edit.json()["hypothesis"]

            # List experiments endpoint returns saved plan.
            exps_list = client.get(f"/sessions/{session_id}/experiments")
            assert exps_list.status_code == 200
            assert len(exps_list.json()) == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
