"""Tests for Phase 7 evaluation metrics, ablation reporting, and grounding checks."""

import sys
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.baseline import run_baseline_rag
from app.config import Settings
from app.db import (
    Base,
    Chunk,
    Claim,
    ClaimRelation,
    Gap,
    Paper,
    PaperPage,
    ResearchSession,
    SessionPaper,
)
from app.llm import LLMUsage
from app.report import generate_full_report
from app.schemas import BaselineReportDraft, FullReportDraft, ReportSection

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import (  # noqa: E402
    compute_cohens_kappa,
    compute_precision_recall_f1,
    compute_retrieval_recall,
    parse_inline_citations,
)
from evaluation.run_ablation import build_summary_markdown, run_ablation_suite  # noqa: E402


def _usage(model: str = "gemini-3.8-flash") -> LLMUsage:
    return LLMUsage(
        model=model,
        cached=False,
        prompt_tokens=200,
        output_tokens=80,
        total_tokens=280,
        latency_seconds=0.25,
    )


def test_parse_inline_citations_ignores_references_section() -> None:
    """parse_inline_citations inspects body prose only, not generated references."""
    md = (
        "# Report\n\n"
        "E-GraphSAGE works [Paper 1, p.3]. Another study [Paper 2] agrees.\n\n"
        "## References (Rendered from Database)\n\n"
        "- **[Paper 99]** Should Not Parse.\n"
    )
    assert parse_inline_citations(md) == [(1, 3), (2, None)]


def test_precision_recall_f1_and_cohens_kappa_math() -> None:
    """Deterministic classification metrics and kappa return exact values."""
    y_true = ["supports", "contradicts", "qualifies", "supports"]
    y_pred = ["supports", "contradicts", "supports", "supports"]
    cls_metrics = compute_precision_recall_f1(y_true, y_pred)

    assert cls_metrics["n_items"] == 4
    assert cls_metrics["accuracy"] == 0.75
    assert cls_metrics["per_label"]["contradicts"]["f1"] == 1.0
    assert cls_metrics["per_label"]["qualifies"]["recall"] == 0.0

    identical = compute_cohens_kappa(y_true, y_true)
    assert identical["observed_agreement"] == 1.0
    assert identical["kappa"] == 1.0

    mixed = compute_cohens_kappa(
        ["supports", "contradicts", "supports", "qualifies"],
        ["supports", "supports", "supports", "qualifies"],
    )
    assert mixed["observed_agreement"] == 0.75
    assert mixed["kappa"] > 0.5


def test_compute_retrieval_recall_matches_doi_arxiv_and_titles() -> None:
    """compute_retrieval_recall deduplicates DOI, arXiv, and fuzzy title matches."""
    survey_refs = [
        {"title": "E-GraphSAGE for IoT", "doi": "https://doi.org/10.1109/EGS"},
        {"title": "Anomal-E Self-Supervised", "arxiv_id": "2207.06819"},
        {"title": "Dynamic Temporal Graph Intrusion Detection Networks"},
        {"title": "Completely Unseen Reference Paper", "doi": "10.1000/unseen"},
    ]
    discovered = [
        {"title": "Different casing", "doi": "10.1109/egs"},
        {"title": "Anomal E", "arxiv_id": "2207.06819"},
        {"title": "Dynamic Temporal Graph Intrusion Detection Networks Survey"},
    ]
    stats = compute_retrieval_recall(survey_refs, discovered, jaccard_threshold=0.8)
    assert stats["total_references"] == 4
    assert stats["matched_count"] == 3
    assert stats["recall"] == 0.75
    assert len(stats["missed_references"]) == 1


def test_ablation_suite_runs_four_configurations_and_scores_grounding(
    tmp_path: Path,
) -> None:
    """run_ablation_suite scores baseline, two ablations, and full deterministically."""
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
                question="gnn intrusion detection",
                plan={"search_queries": ["gnn intrusion detection"]},
            )
            db.add(session)
            db.flush()

            p1 = Paper(
                title="E-GraphSAGE",
                normalized_title="e graphsage",
                authors=["W. Lo"],
                year=2022,
                doi="10.1109/1",
                source="both",
                extraction_status="extracted",
                page_count=4,
            )
            p2 = Paper(
                title="Structural Attack on GNN-IDS",
                normalized_title="structural attack on gnn ids",
                authors=["A. Researcher"],
                year=2025,
                arxiv_id="2501.0001",
                source="arxiv",
                extraction_status="extracted",
                page_count=5,
            )
            db.add_all([p1, p2])
            db.flush()

            db.add_all(
                [
                    SessionPaper(session_id=session.id, paper_id=p1.id, rank=1),
                    SessionPaper(session_id=session.id, paper_id=p2.id, rank=2),
                ]
            )
            for page_n in range(1, 5):
                db.add(
                    PaperPage(
                        paper_id=p1.id,
                        page_number=page_n,
                        text="text",
                        char_count=4,
                    )
                )
            for page_n in range(1, 6):
                db.add(
                    PaperPage(
                        paper_id=p2.id,
                        page_number=page_n,
                        text="text",
                        char_count=4,
                    )
                )

            chunk_text = "E-GraphSAGE achieves high F1 on IoT."
            chunk_text_2 = "Structural attacks reduce edge graph accuracy."
            db.add_all(
                [
                    Chunk(
                        paper_id=p1.id,
                        page_number=2,
                        chunk_index=0,
                        text=chunk_text,
                        char_count=len(chunk_text),
                        embedding=[1.0, 0.0],
                    ),
                    Chunk(
                        paper_id=p2.id,
                        page_number=3,
                        chunk_index=0,
                        text=chunk_text_2,
                        char_count=len(chunk_text_2),
                        embedding=[0.9, 0.1],
                    ),
                ]
            )
            c1 = Claim(
                session_id=session.id,
                paper_id=p1.id,
                page_number=2,
                claim_text="E-GraphSAGE detects IoT flows.",
                quote="E-GraphSAGE achieves high detection rates on IoT.",
                verified=True,
                embedding=[1.0, 0.0],
            )
            c2 = Claim(
                session_id=session.id,
                paper_id=p2.id,
                page_number=3,
                claim_text="Adversarial graphs degrade GNN-IDS.",
                quote="Structural attacks reduce F1 across edge graphs.",
                verified=True,
                embedding=[0.9, 0.1],
            )
            c3_unver = Claim(
                session_id=session.id,
                paper_id=p2.id,
                page_number=4,
                claim_text="Hallucinated claim without page support.",
                quote="Unmatched string.",
                verified=False,
            )
            db.add_all([c1, c2, c3_unver])
            db.flush()

            db.add(
                ClaimRelation(
                    session_id=session.id,
                    claim_a_id=c1.id,
                    claim_b_id=c2.id,
                    label="contradicts",
                    reason="Robustness drops under attack.",
                    similarity=0.85,
                )
            )
            db.add(
                Gap(
                    session_id=session.id,
                    title="E-GraphSAGE on CTU-13",
                    description="Not found in the retrieved corpus of 2 papers.",
                    method_name="E-GraphSAGE",
                    dataset_name="CTU-13",
                    why_proposed="Empty cell.",
                    supporting_claim_ids=[c1.id],
                    supporting_relation_ids=[],
                    queries_used=["gnn intrusion detection", "E-GraphSAGE CTU-13"],
                    counter_search_query="E-GraphSAGE CTU-13",
                    counter_search_result={"hits_count": 2, "matched_hits_count": 0},
                    status="candidate",
                )
            )
            db.commit()

            def _fake_baseline_llm(
                **_kwargs: object,
            ) -> tuple[BaselineReportDraft, LLMUsage]:
                return BaselineReportDraft(
                    executive_summary="RAG summary [Paper 1, p.2].",
                    sections=[
                        ReportSection(
                            heading="Findings",
                            body="Flow detection works [Paper 1, p.99].",
                            cited_paper_ids=[p1.id],
                        )
                    ],
                    candidate_gaps=["More robustness evaluation needed."],
                    limitations=["Top-k passage window."],
                ), _usage()

            def _fake_full_llm(
                **_kwargs: object,
            ) -> tuple[FullReportDraft, LLMUsage]:
                return FullReportDraft(
                    executive_summary=(
                        "Grounded summary [Paper 1, p.2] and [Paper 2, p.3]."
                    ),
                    sections=[
                        ReportSection(
                            heading="Evidence",
                            body="Findings cite [Paper 1, p.2] and [Paper 2, p.3].",
                            cited_paper_ids=[p1.id, p2.id],
                        )
                    ],
                    tension_analysis="Structural attacks challenge robustness.",
                    gap_rationale="Not found in the retrieved corpus of 2 papers.",
                    experiment_overview="Evaluate on CTU-13.",
                    limitations=["Corpus has 2 papers."],
                ), _usage()

            settings = Settings(_env_file=None, data_dir=tmp_path)

            def _offline_baseline(
                session_db: object,
                sid: int,
                cfg: Settings,
            ) -> object:
                return run_baseline_rag(
                    session_db,  # type: ignore[arg-type]
                    sid,
                    cfg,
                    embed_passages_fn=lambda texts, **_kw: [[1.0, 0.0] for _ in texts],
                    embed_query_fn=lambda *_args, **_kw: [1.0, 0.0],
                    llm_fn=_fake_baseline_llm,
                )

            def _offline_full(
                session_db: object,
                sid: int,
                cfg: Settings,
                *,
                include_unverified: bool = False,
                include_relations: bool = True,
            ) -> object:
                return generate_full_report(
                    session_db,  # type: ignore[arg-type]
                    sid,
                    cfg,
                    include_unverified=include_unverified,
                    include_relations=include_relations,
                    llm_fn=_fake_full_llm,
                )

            # Verify ablation #2 keeps unverified_claims_dropped=0 and labels inclusion.
            ablation_no_quote = _offline_full(
                db,
                session.id,
                settings,
                include_unverified=True,
                include_relations=True,
            )
            assert ablation_no_quote.kind == "ablation_no_quote_check"  # type: ignore[attr-defined]
            assert ablation_no_quote.unverified_claims_dropped == 0  # type: ignore[attr-defined]
            assert "1 unverified" in ablation_no_quote.content  # type: ignore[attr-defined]

            payload = run_ablation_suite(
                db,
                session.id,
                settings,
                fresh=True,
                results_dir=tmp_path / "results",
                run_baseline_fn=_offline_baseline,
                generate_full_report_fn=_offline_full,
            )
            assert payload["verified_claims"] == 2
            assert payload["unverified_claims_dropped"] == 1
            assert set(payload["configurations"]) == {
                "baseline_rag",
                "ablation_no_quote_check",
                "ablation_no_relations",
                "full",
            }

            rag_eval = payload["configurations"]["baseline_rag"]
            full_eval = payload["configurations"]["full"]
            assert rag_eval["page_validity_rate"] == 0.5  # p.2 valid, p.99 invalid
            assert full_eval["page_validity_rate"] == 1.0
            assert full_eval["quote_backed_page_rate"] == 1.0
            assert full_eval["has_highlighted_contradictions"] is True
            assert (
                payload["configurations"]["ablation_no_relations"][
                    "has_highlighted_contradictions"
                ]
                is False
            )

            summary_md = build_summary_markdown(payload)
            assert "4. Full ResearchLoop System" in summary_md
            assert (tmp_path / "results" / "ablation_results.json").exists()
            assert (tmp_path / "results" / "ablation_summary.md").exists()
    finally:
        engine.dispose()
