"""Tests for Phase 6 planner, full report, LangGraph interrupts, and MCPServer."""

from collections.abc import Iterator
from pathlib import Path

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.analysis import extract_and_verify_claims
from app.config import Settings, get_settings
from app.db import (
    Base,
    Claim,
    Paper,
    PaperPage,
    Report,
    ResearchSession,
    SessionPaper,
    get_db,
)
from app.experiment import plan_experiment_for_gap
from app.gaps import find_candidate_gaps
from app.graph import build_workflow_graph
from app.llm import LLMUsage
from app.main import app, get_workflow_graph
from app.mcp_server import mcp
from app.planner import generate_research_plan
from app.report import generate_full_report
from app.schemas import (
    CandidateGapDraft,
    ClaimRelationDraft,
    ExperimentPlanDraft,
    ExtractedClaimDraft,
    FullReportDraft,
    GapAnalysisDraft,
    MatrixCellDraft,
    PageText,
    PaperCandidate,
    PaperClaimsDraft,
    RelationBatchDraft,
    ReportSection,
    ResearchPlanDraft,
)
from app.search import ingest_approved_papers, search_and_store_candidates
from app.synthesis import synthesize_claim_relations


def _fake_usage(model: str) -> LLMUsage:
    return LLMUsage(
        model=model,
        cached=False,
        prompt_tokens=100,
        output_tokens=50,
        total_tokens=150,
        latency_seconds=0.1,
    )


def test_full_report_renders_db_references_and_drops_hallucinated_ids(
    tmp_path: Path,
) -> None:
    """generate_full_report excludes unverified claims and renders DB references."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with session_factory() as db:
            session = ResearchSession(
                question="GNNs for encrypted intrusion detection",
                plan={"search_queries": ["gnn encrypted intrusion"]},
            )
            db.add(session)
            db.flush()

            paper = Paper(
                title="E-GraphSAGE IoT",
                normalized_title="e graphsage iot",
                authors=["Wai Weng Lo"],
                year=2022,
                doi="10.1109/noms.2022",
                source="both",
                extraction_status="extracted",
                page_count=1,
            )
            db.add(paper)
            db.flush()
            db.add(SessionPaper(session_id=session.id, paper_id=paper.id, rank=1))
            db.add_all(
                [
                    Claim(
                        session_id=session.id,
                        paper_id=paper.id,
                        page_number=1,
                        claim_text="E-GraphSAGE detects IoT botnets.",
                        quote="E-GraphSAGE detects IoT botnet flows accurately.",
                        verified=True,
                    ),
                    Claim(
                        session_id=session.id,
                        paper_id=paper.id,
                        page_number=1,
                        claim_text="Hallucinated claim should be dropped.",
                        quote="Not on page.",
                        verified=False,
                    ),
                ]
            )
            db.commit()

            def _fake_report_llm(**kwargs: object) -> tuple[FullReportDraft, LLMUsage]:
                prompt = str(kwargs["prompt"])
                assert "Hallucinated claim should be dropped" not in prompt
                assert "<<<BEGIN_UNTRUSTED_SYNTHESIS_DATA>>>" in prompt
                return FullReportDraft(
                    executive_summary="Summary citing [Paper 1, p.1].",
                    sections=[
                        ReportSection(
                            heading="Verified Evidence",
                            body="E-GraphSAGE detects IoT botnets [Paper 1, p.1].",
                            cited_paper_ids=[paper.id, 99999],
                        )
                    ],
                    tension_analysis="No unresolved conflicts in this small sample.",
                    gap_rationale="Not found in the retrieved corpus of 1 papers.",
                    experiment_overview="Proposed evaluation on encrypted traffic.",
                    limitations=["Small single-paper unit test corpus."],
                ), _fake_usage("gemini-3.8-flash")

            settings = Settings(_env_file=None, data_dir=tmp_path)
            result = generate_full_report(
                db,
                session.id,
                settings,
                llm_fn=_fake_report_llm,
            )

            assert result.verified_claims_count == 1
            assert result.unverified_claims_dropped == 1
            assert result.cited_paper_ids == [paper.id]
            assert "99999" not in result.content
            assert "**Unverified Claims Dropped:** 1" in result.content
            assert "## References (Rendered from Database)" in result.content
            assert "DOI: 10.1109/noms.2022" in result.content
    finally:
        engine.dispose()


def test_langgraph_workflow_pauses_survives_rebuild_and_completes(
    tmp_path: Path,
) -> None:
    """Workflow pauses at 3 interrupts, survives graph rebuild, and writes Report."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    settings = Settings(_env_file=None, data_dir=tmp_path)
    checkpointer = MemorySaver()

    def _fake_download(_url: str | None, dest: Path, **_k: object) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"%PDF-1.4 mock")
        return dest

    def _build_test_graph() -> object:
        return build_workflow_graph(
            checkpointer,
            session_factory=session_factory,
            settings=settings,
            plan_fn=lambda db, sid, cfg, *, target_papers=15: generate_research_plan(
                db,
                sid,
                cfg,
                target_papers=target_papers,
                llm_fn=lambda **_kw: (
                    ResearchPlanDraft(
                        refined_question="GNNs for encrypted IoT intrusion detection",
                        scope_notes="Focus on 2021-2026 flow-graph works.",
                        search_queries=["gnn intrusion detection", "graphsage iot"],
                        inclusion_criteria=["Peer-reviewed or arXiv PDF"],
                        exclusion_criteria=["Non-network domains"],
                    ),
                    _fake_usage("gemini-3.8-flash"),
                ),
            ),
            search_candidates_fn=lambda db, sid, q, cfg, **kw: (
                search_and_store_candidates(
                    db,
                    sid,
                    q,
                    cfg,
                    arxiv_search_fn=lambda *_a, **_k: [
                        PaperCandidate(
                            title="Paper Alpha",
                            authors=["Alice"],
                            year=2023,
                            arxiv_id="2301.00001",
                            pdf_url="https://example.org/a.pdf",
                            source="arxiv",
                        )
                    ],
                    openalex_search_fn=lambda *_a, **_k: [
                        PaperCandidate(
                            title="Paper Beta",
                            authors=["Bob"],
                            year=2024,
                            openalex_id="W2",
                            pdf_url="https://example.org/b.pdf",
                            source="openalex",
                        )
                    ],
                )
            ),
            ingest_approved_fn=lambda db, sid, cfg: ingest_approved_papers(
                db,
                sid,
                cfg,
                download_fn=_fake_download,
                extract_fn=lambda path, **_k: [
                    PageText(
                        page_number=1,
                        text=(
                            f"Exact verified sentence in {path.stem} reporting "
                            "95.0% F1 on network intrusion flows."
                        ),
                        char_count=85,
                    )
                ],
            ),
            analyze_claims_fn=lambda db, sid, cfg, *, paper_ids=None: (
                extract_and_verify_claims(
                    db,
                    sid,
                    cfg,
                    paper_ids=paper_ids,
                    llm_fn=lambda **kw: (
                        PaperClaimsDraft(
                            claims=[
                                ExtractedClaimDraft(
                                    claim_text="Achieves 95% F1 on network flows.",
                                    claim_type="finding",
                                    page_number=1,
                                    quote=(
                                        "Exact verified sentence in "
                                        + (
                                            "arxiv_2301.00001"
                                            if "Paper Alpha" in str(kw["prompt"])
                                            else "openalex_W2"
                                        )
                                        + " reporting 95.0% F1 on "
                                        "network intrusion flows."
                                    ),
                                ),
                            ]
                        ),
                        _fake_usage("gemini-3.5-flash-lite"),
                    ),
                    embed_passages_fn=lambda texts, **_k: [
                        [1.0] + [0.0] * 383 for _ in texts
                    ],
                )
            ),
            relate_fn=lambda db, sid, cfg: synthesize_claim_relations(
                db,
                sid,
                cfg,
                llm_fn=lambda **_k: (
                    RelationBatchDraft(
                        relations=[
                            ClaimRelationDraft(
                                claim_a_id=1,
                                claim_b_id=2,
                                label="supports",
                                reason="Both papers report 95% F1 on flow graphs.",
                            )
                        ]
                    ),
                    _fake_usage("gemini-3.5-flash-lite"),
                ),
            ),
            gaps_fn=lambda db, sid, cfg: find_candidate_gaps(
                db,
                sid,
                cfg,
                llm_fn=lambda **_k: (
                    GapAnalysisDraft(
                        methods=["GraphSAGE", "GAT"],
                        datasets=["BoT-IoT", "Encrypted QUIC"],
                        observed_cells=[
                            MatrixCellDraft(
                                method_name="GraphSAGE",
                                dataset_name="BoT-IoT",
                                paper_ids=[1],
                                claim_ids=[1],
                                summary="Covered",
                            )
                        ],
                        candidate_gaps=[
                            CandidateGapDraft(
                                title="GAT on Encrypted QUIC",
                                method_name="GAT",
                                dataset_name="Encrypted QUIC",
                                description="Not evaluated in corpus.",
                                why_proposed="Empty cell in matrix.",
                                supporting_claim_ids=[1],
                                supporting_relation_ids=[1],
                                counter_search_query="gat encrypted quic intrusion",
                            )
                        ],
                    ),
                    _fake_usage("gemini-3.8-flash"),
                ),
                openalex_search_fn=lambda *_a, **_k: [],
            ),
            experiment_fn=lambda db, sid, cfg, *, gap_id=None: plan_experiment_for_gap(
                db,
                sid,
                cfg,
                gap_id=gap_id,
                llm_fn=lambda **_k: (
                    ExperimentPlanDraft(
                        hypothesis="GAT improves encrypted QUIC F1 over GraphSAGE.",
                        baseline="GraphSAGE",
                        independent_variables=["GNN model"],
                        dependent_variables=["Macro-F1"],
                        control_variables=["Fixed split"],
                        dataset="CESNET-QUIC22",
                        metrics=["Macro-F1"],
                        procedure=["Step 1 build graphs", "Step 2 evaluate F1"],
                        expected_outcome="Confirm or refute F1 gain.",
                    ),
                    _fake_usage("gemini-3.8-flash"),
                ),
            ),
            report_fn=lambda db, sid, cfg: generate_full_report(
                db,
                sid,
                cfg,
                llm_fn=lambda **_k: (
                    FullReportDraft(
                        executive_summary=(
                            "Both verified studies support flow GNNs [Paper 1, p.1]."
                        ),
                        sections=[
                            ReportSection(
                                heading="Synthesis",
                                body="Consistent results [Paper 1, p.1; Paper 2, p.1].",
                                cited_paper_ids=[1, 2],
                            )
                        ],
                        tension_analysis="Agreement observed across both studies.",
                        gap_rationale="Not found in retrieved corpus of 2 papers.",
                        experiment_overview="Evaluate GAT on CESNET-QUIC22.",
                        limitations=["Two-paper test run."],
                    ),
                    _fake_usage("gemini-3.8-flash"),
                ),
            ),
        )

    def _override_db() -> Iterator[Session]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    def _override_settings() -> Settings:
        return settings

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = _override_settings
    app.dependency_overrides[get_workflow_graph] = _build_test_graph

    try:
        with TestClient(app) as client:
            # 1. Start workflow -> pauses at Gate 1 (approve_plan).
            start_resp = client.post(
                "/workflows/start",
                json={
                    "question": "GNNs for encrypted IoT intrusion",
                    "target_papers": 2,
                },
            )
            assert start_resp.status_code == 200
            state1 = start_resp.json()
            assert state1["paused"] is True
            assert state1["pending_gate"] == "approve_plan"
            sid = state1["session_id"]

            # Simulate server restart by rebuilding graph from same checkpointer.
            app.dependency_overrides[get_workflow_graph] = _build_test_graph
            status_after_restart = client.get(f"/sessions/{sid}/workflow").json()
            assert status_after_restart["paused"] is True
            assert status_after_restart["pending_gate"] == "approve_plan"

            # 2. Resume Gate 1 -> runs discover -> pauses at Gate 2 (approve_papers).
            resume1 = client.post(
                f"/sessions/{sid}/workflow/resume",
                json={"decision": {"search_queries": ["gnn intrusion detection"]}},
            )
            assert resume1.status_code == 200
            state2 = resume1.json()
            assert state2["paused"] is True
            assert state2["pending_gate"] == "approve_papers"
            paper_ids = [p["id"] for p in state2["interrupt_payload"]["papers"]]
            assert len(paper_ids) == 2

            # 3. Resume Gate 2 -> analyzes, relates, finds gaps -> pauses at Gate 3.
            resume2 = client.post(
                f"/sessions/{sid}/workflow/resume",
                json={"decision": {"paper_ids": paper_ids}},
            )
            assert resume2.status_code == 200
            state3 = resume2.json()
            assert state3["paused"] is True
            assert state3["pending_gate"] == "approve_gap"
            gap_id = state3["interrupt_payload"]["gaps"][0]["id"]

            # 4. Resume Gate 3 -> plans experiment + generates final Report.
            resume3 = client.post(
                f"/sessions/{sid}/workflow/resume",
                json={"decision": {"gap_id": gap_id}},
            )
            assert resume3.status_code == 200
            final_state = resume3.json()
            assert final_state["paused"] is False
            assert final_state["status"] == "completed"
            assert final_state["state_values"]["report_id"] is not None

            sessions_resp = client.get("/sessions")
            assert sessions_resp.status_code == 200
            assert len(sessions_resp.json()) == 1

        with session_factory() as check_db:
            reports = check_db.scalars(select(Report)).all()
            assert len(reports) == 1
            assert reports[0].kind == "full"
            assert len(check_db.scalars(select(PaperPage)).all()) == 2
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_mcp_server_registers_expected_tools() -> None:
    """MCPServer v2 instance registers ResearchLoop's four literature tools."""
    tool_names = {tool.name for tool in mcp._tool_manager.list_tools()}
    assert {
        "search_literature",
        "get_verified_claims",
        "get_candidate_gaps",
        "get_paper_pages",
    }.issubset(tool_names)
