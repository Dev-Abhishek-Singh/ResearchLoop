"""Run and score the 4-configuration ResearchLoop ablation benchmark.

Why it exists: compares Plain RAG, No-Quote-Check, No-Relations, and Full system
on identical retrieved papers and the same smart model (Gemini Flash).
Pipeline stage: Phase 7 core evaluation outputting JSON and Markdown summary tables.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.baseline import run_baseline_rag  # noqa: E402
from app.config import Settings, get_settings  # noqa: E402
from app.db import (  # noqa: E402
    Paper,
    Report,
    ResearchSession,
    SessionPaper,
    create_db_engine,
    create_session_factory,
)
from app.report import generate_full_report  # noqa: E402
from evaluation.metrics import evaluate_report_grounding  # noqa: E402

CONFIG_ORDER = (
    "baseline_rag",
    "ablation_no_quote_check",
    "ablation_no_relations",
    "full",
)

CONFIG_LABELS = {
    "baseline_rag": "1. Plain RAG Baseline",
    "ablation_no_quote_check": "2. Full w/o Quote Verification",
    "ablation_no_relations": "3. Full w/o Cross-Paper Relations",
    "full": "4. Full ResearchLoop System",
}


def _select_persisted_report(
    db: Session,
    session_id: int,
    kind: str,
) -> Report | None:
    """Return the first non-zero-latency persisted report of `kind`, else latest."""
    rows = db.scalars(
        select(Report)
        .where(Report.session_id == session_id, Report.kind == kind)
        .order_by(Report.id.asc())
    ).all()
    if not rows:
        return None
    for row in rows:
        if row.latency_seconds > 0.0:
            return row
    return rows[-1]


def ensure_ablation_reports(
    db: Session,
    session_id: int,
    settings: Settings,
    *,
    fresh: bool = False,
    run_baseline_fn: Any = run_baseline_rag,
    generate_full_report_fn: Any = generate_full_report,
) -> dict[str, Report]:
    """Run or load all four benchmark report variants for a session.

    Args:
        db: Open SQLAlchemy session.
        session_id: Extracted ResearchSession ID with claims and gaps populated.
        settings: Application Settings loaded from environment.
        fresh: When True, force execution of all 4 configurations even if reports exist.
        run_baseline_fn: Baseline RAG callable (overrideable in tests).
        generate_full_report_fn: Full report callable (overrideable in tests).

    Returns:
        Mapping from configuration kind to persisted Report ORM row.

    Raises:
        ValueError: If `session_id` does not exist or lacks extracted papers.
    """
    session_row = db.get(ResearchSession, session_id)
    if session_row is None:
        raise ValueError(f"Session {session_id} does not exist.")

    extracted_count = len(
        db.scalars(
            select(Paper.id)
            .join(SessionPaper, SessionPaper.paper_id == Paper.id)
            .where(
                SessionPaper.session_id == session_id,
                Paper.extraction_status == "extracted",
            )
        ).all()
    )
    if extracted_count == 0:
        raise ValueError(f"Session {session_id} has zero extracted papers.")

    reports: dict[str, Report] = {}
    for kind in CONFIG_ORDER:
        existing = None if fresh else _select_persisted_report(db, session_id, kind)
        if existing is not None:
            reports[kind] = existing
            continue

        if kind == "baseline_rag":
            res = run_baseline_fn(db, session_id, settings)
            row = db.get(Report, res.report_id)
        elif kind == "ablation_no_quote_check":
            res = generate_full_report_fn(
                db,
                session_id,
                settings,
                include_unverified=True,
                include_relations=True,
            )
            row = db.get(Report, res.report_id)
        elif kind == "ablation_no_relations":
            res = generate_full_report_fn(
                db,
                session_id,
                settings,
                include_unverified=False,
                include_relations=False,
            )
            row = db.get(Report, res.report_id)
        else:
            res = generate_full_report_fn(
                db,
                session_id,
                settings,
                include_unverified=False,
                include_relations=True,
            )
            row = db.get(Report, res.report_id)

        if row is None:
            raise RuntimeError(f"Persisted report row missing after generating {kind}.")
        reports[kind] = row

    return reports


def build_summary_markdown(payload: dict[str, Any]) -> str:
    """Format quantitative ablation measurements as a clean Markdown report.

    Args:
        payload: Complete evaluation dictionary returned by `run_ablation_suite`.

    Returns:
        Formatted Markdown summary table and provenance notes.

    Raises:
        None.
    """
    lines = [
        "# ResearchLoop Ablation Results",
        "",
        f"- **Generated at (UTC):** {payload['generated_at']}",
        f"- **Session ID:** {payload['session_id']}",
        f"- **Research Question:** {payload['question']}",
        f"- **Corpus:** {payload['corpus_papers_extracted']} extracted papers "
        f"({payload['verified_claims']} verified claims, "
        f"{payload['unverified_claims_dropped']} unverified dropped, "
        f"{payload['relations_total']} cross-paper relations / "
        f"{payload['contradictions_total']} contradictions, "
        f"{payload['gaps_total']} gaps / "
        f"{payload['gaps_weakened_by_counter_search']} weakened by counter-search)",
        f"- **Report Model:** `{payload['model']}`",
        "",
        "## Four-Configuration Comparison (Same Papers, Same Smart Model)",
        "",
        "| Configuration | Report ID | Cited Papers | Inline `[Paper, p.]` Valid | "
        "Quote-Backed Pages | Contradictions Surfaced | Corpus/Counter-Search Scope | "
        "Tokens (In / Out) | Latency (s) | Words |",
        "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]

    for kind in CONFIG_ORDER:
        m = payload["configurations"][kind]
        page_valid = (
            f"{m['valid_paper_page_citations']}/{m['page_specified_citations']} "
            f"({m['page_validity_rate'] * 100:.1f}%)"
            if m["page_specified_citations"]
            else "0/0 (N/A)"
        )
        quote_backed = (
            f"{m['quote_backed_page_citations']}/{m['page_specified_citations']} "
            f"({m['quote_backed_page_rate'] * 100:.1f}%)"
            if m["page_specified_citations"]
            else "0/0 (N/A)"
        )
        scope_flag = (
            "Yes"
            if (
                m["has_corpus_qualified_wording"] and m["has_counter_search_provenance"]
            )
            else "No"
        )
        lines.append(
            f"| {CONFIG_LABELS[kind]} | #{m['report_id']} | "
            f"{m['cited_papers_count']} | {page_valid} | {quote_backed} | "
            f"{m['relations_available']} (table={m['has_highlighted_contradictions']}) "
            f"| {scope_flag} | {m['prompt_tokens']} / {m['output_tokens']} | "
            f"{m['latency_seconds']:.2f} | {m['word_count']} |"
        )

    total_claims = payload["verified_claims"] + payload["unverified_claims_dropped"]
    lines.extend(
        [
            "",
            "## Automated Key Findings",
            "",
            "- **Quote verification filtering:** Dropped "
            f"{payload['unverified_claims_dropped']} of {total_claims} "
            "extracted claims whose verbatim quotes failed deterministic page "
            "verification before synthesis (`ablation_no_quote_check` allowed "
            "all of them into the prompt).",
            "- **Cross-paper synthesis & gaps:** `full` surfaces "
            f"{payload['configurations']['full']['relations_available']} non-rejected "
            "cross-paper contradictions alongside highlighted contradiction pairs, "
            "whereas `baseline_rag` and `ablation_no_relations` synthesize without "
            "explicit claim-relation verification.",
            "- **Human audit status:** Automated checks verify citation existence, "
            "page numbers, quote backing, contradiction routing, and token/latency "
            "cost; manual unsupported-claim sampling, blind rubric scoring, and "
            "Cohen's kappa templates live under `evaluation/labels/` (not pre-filled "
            "with synthetic scores).",
            "",
        ]
    )
    return "\n".join(lines)


def run_ablation_suite(
    db: Session,
    session_id: int,
    settings: Settings,
    *,
    fresh: bool = False,
    results_dir: Path | None = None,
    run_baseline_fn: Any = run_baseline_rag,
    generate_full_report_fn: Any = generate_full_report,
) -> dict[str, Any]:
    """Execute and score all four configurations and write JSON/Markdown artifacts.

    Args:
        db: Open SQLAlchemy session.
        session_id: Target ResearchSession ID.
        settings: Application Settings object.
        fresh: Whether to regenerate existing reports cleanly.
        results_dir: Optional output directory (defaults to `evaluation/results`).
        run_baseline_fn: Baseline RAG callable (overrideable in tests).
        generate_full_report_fn: Full report callable (overrideable in tests).

    Returns:
        Full structured evaluation payload written to disk.

    Raises:
        ValueError: If the session does not exist or lacks extracted papers.
    """
    reports = ensure_ablation_reports(
        db,
        session_id,
        settings,
        fresh=fresh,
        run_baseline_fn=run_baseline_fn,
        generate_full_report_fn=generate_full_report_fn,
    )
    session_row = db.get(ResearchSession, session_id)
    assert session_row is not None

    extracted_count = len(
        db.scalars(
            select(Paper.id)
            .join(SessionPaper, SessionPaper.paper_id == Paper.id)
            .where(
                SessionPaper.session_id == session_id,
                Paper.extraction_status == "extracted",
            )
        ).all()
    )

    configs_eval = {
        kind: evaluate_report_grounding(db, session_id, report)
        for kind, report in reports.items()
    }
    full_eval = configs_eval["full"]

    payload: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "question": session_row.question,
        "model": settings.llm_model_smart,
        "corpus_papers_extracted": extracted_count,
        "verified_claims": full_eval["session_verified_claims"],
        "unverified_claims_dropped": full_eval["session_unverified_claims"],
        "relations_total": full_eval["relations_total_active"],
        "contradictions_total": full_eval["relations_available"],
        "gaps_total": full_eval["session_gaps_total"],
        "gaps_weakened_by_counter_search": (
            full_eval["session_gaps_weakened_by_counter_search"]
        ),
        "configurations": configs_eval,
    }

    out_dir = results_dir or (PROJECT_ROOT / "evaluation" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "ablation_results.json"
    md_path = out_dir / "ablation_summary.md"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(build_summary_markdown(payload), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for running the Phase 7 four-configuration ablation."""
    parser = argparse.ArgumentParser(
        description="Run baseline + two ablations + full ResearchLoop comparison.",
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=1,
        help="Target PostgreSQL ResearchSession ID (default: 1).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Force fresh report generation instead of reusing persisted reports.",
    )
    args = parser.parse_args()

    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as db:
            payload = run_ablation_suite(
                db,
                args.session_id,
                settings,
                fresh=args.fresh,
            )
    finally:
        engine.dispose()

    print(build_summary_markdown(payload))


if __name__ == "__main__":
    main()
