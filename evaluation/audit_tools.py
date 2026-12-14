"""Export human-audit CSV templates and score human or SciFact evaluations.

Why it exists: prepares blind claim audits, 100-pair relation sheets, and rubric
templates without ever fabricating human ratings, and scores filled CSVs cleanly.
Pipeline stage: Phase 7 human-in-the-loop audit & inter-rater agreement tooling.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.db import (  # noqa: E402
    Claim,
    ClaimRelation,
    Report,
    create_db_engine,
    create_session_factory,
)
from evaluation.metrics import (  # noqa: E402
    compute_cohens_kappa,
    compute_precision_recall_f1,
)


def export_audit_templates(
    *,
    session_id: int,
    claim_limit: int = 30,
    pair_limit: int = 100,
    labels_dir: Path | None = None,
) -> dict[str, Path]:
    """Export blank human-labeling CSVs from PostgreSQL for manual audit.

    Args:
        session_id: Target ResearchSession ID.
        claim_limit: Max verified + unverified claims to sample for manual audit.
        pair_limit: Max cross-paper claim pairs to export for dual-rater grading.
        labels_dir: Output directory (defaults to `evaluation/labels`).

    Returns:
        Dictionary mapping template names to created CSV file paths.

    Raises:
        ValueError: If no claims exist for `session_id`.
    """
    out_dir = labels_dir or (PROJECT_ROOT / "evaluation" / "labels")
    out_dir.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as db:
            claims = db.scalars(
                select(Claim)
                .where(Claim.session_id == session_id)
                .order_by(Claim.verified.asc(), Claim.id.asc())
                .limit(claim_limit)
            ).all()
            if not claims:
                raise ValueError(f"Session {session_id} has zero claims to export.")

            relations = db.scalars(
                select(ClaimRelation)
                .options(
                    selectinload(ClaimRelation.claim_a),
                    selectinload(ClaimRelation.claim_b),
                )
                .where(ClaimRelation.session_id == session_id)
                .order_by(ClaimRelation.id.asc())
                .limit(pair_limit)
            ).all()

            reports = db.scalars(
                select(Report)
                .where(Report.session_id == session_id)
                .order_by(Report.id.asc())
            ).all()
    finally:
        engine.dispose()

    claims_csv = out_dir / "claim_audit_template.csv"
    with claims_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "claim_id",
                "paper_id",
                "page_number",
                "system_verified",
                "verification_reason",
                "claim_text",
                "quote",
                "human_quote_supports_claim_yes_no",
                "notes",
            ]
        )
        for claim in claims:
            writer.writerow(
                [
                    claim.id,
                    claim.paper_id,
                    claim.page_number,
                    claim.verified,
                    claim.verification_reason or "",
                    claim.claim_text,
                    claim.quote,
                    "",
                    "",
                ]
            )

    rater1_csv = out_dir / "relation_audit_rater1.csv"
    rater2_csv = out_dir / "relation_audit_rater2.csv"
    for rater_path in (rater1_csv, rater2_csv):
        with rater_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "relation_id",
                    "claim_a_id",
                    "claim_a_paper",
                    "claim_a_text",
                    "claim_a_quote",
                    "claim_b_id",
                    "claim_b_paper",
                    "claim_b_text",
                    "claim_b_quote",
                    "rater_label_supports_contradicts_qualifies_insufficient",
                    "notes",
                ]
            )
            for rel in relations:
                # Hide system_label in rater CSVs so human grading stays blind.
                writer.writerow(
                    [
                        rel.id,
                        rel.claim_a_id,
                        rel.claim_a.paper_id,
                        rel.claim_a.claim_text,
                        rel.claim_a.quote,
                        rel.claim_b_id,
                        rel.claim_b.paper_id,
                        rel.claim_b.claim_text,
                        rel.claim_b.quote,
                        "",
                        "",
                    ]
                )

    rubric_csv = out_dir / "report_rubric_template.csv"
    with rubric_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "report_id",
                "blind_label",
                "grounding_1_to_5",
                "synthesis_depth_1_to_5",
                "gap_rigor_1_to_5",
                "clarity_1_to_5",
                "reviewer_id",
                "comments",
            ]
        )
        seen_kinds: set[str] = set()
        blind_index = 1
        for rep in reports:
            if rep.kind in seen_kinds:
                continue
            seen_kinds.add(rep.kind)
            writer.writerow([rep.id, f"System-{blind_index}", "", "", "", "", "", ""])
            blind_index += 1

    return {
        "claim_audit": claims_csv,
        "relation_rater1": rater1_csv,
        "relation_rater2": rater2_csv,
        "report_rubric": rubric_csv,
    }


def _read_column(csv_path: Path, column_name: str) -> list[str]:
    values: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            val = (row.get(column_name) or "").strip()
            if not val:
                raise ValueError(
                    f"Found blank value in {csv_path.name} column '{column_name}'. "
                    "Complete manual human annotation before scoring."
                )
            values.append(val)
    return values


def score_kappa_files(rater1_csv: Path, rater2_csv: Path) -> dict[str, float | int]:
    """Compute Cohen's kappa between two completed human relation-audit CSV files.

    Args:
        rater1_csv: First annotator CSV path.
        rater2_csv: Second annotator CSV path.

    Returns:
        Dictionary with `n_items`, `observed_agreement`, `expected_agreement`, `kappa`.

    Raises:
        ValueError: If labels are blank or row counts mismatch.
    """
    col = "rater_label_supports_contradicts_qualifies_insufficient"
    labels_a = _read_column(rater1_csv, col)
    labels_b = _read_column(rater2_csv, col)
    return compute_cohens_kappa(labels_a, labels_b)


def score_relations_against_session(
    *,
    session_id: int,
    gold_csv: Path,
) -> dict[str, object]:
    """Compare completed human gold relation labels against stored system predictions.

    Args:
        session_id: ResearchSession ID containing ClaimRelation predictions.
        gold_csv: Completed CSV with `relation_id` and gold label column.

    Returns:
        Precision, Recall, F1, and accuracy dictionary.

    Raises:
        ValueError: If CSV contains blank labels or unknown relation IDs.
    """
    col = "rater_label_supports_contradicts_qualifies_insufficient"
    gold_by_id: dict[int, str] = {}
    with gold_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            val = (row.get(col) or "").strip()
            if not val:
                raise ValueError(f"Blank label in {gold_csv.name}; annotate first.")
            gold_by_id[int(row["relation_id"])] = val

    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as db:
            rels = db.scalars(
                select(ClaimRelation).where(
                    ClaimRelation.session_id == session_id,
                    ClaimRelation.id.in_(list(gold_by_id)),
                )
            ).all()
            pred_by_id = {r.id: r.label for r in rels}
    finally:
        engine.dispose()

    y_true: list[str] = []
    y_pred: list[str] = []
    for rel_id, gold_label in gold_by_id.items():
        if rel_id not in pred_by_id:
            raise ValueError(f"Relation {rel_id} not found in session {session_id}.")
        y_true.append(gold_label)
        y_pred.append(pred_by_id[rel_id])

    return compute_precision_recall_f1(y_true, y_pred)


def main() -> None:
    """CLI entrypoint for exporting audit templates and scoring human labels."""
    parser = argparse.ArgumentParser(description="ResearchLoop Phase 7 audit CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    exp_cmd = sub.add_parser("export", help="Export blank human audit CSV templates.")
    exp_cmd.add_argument("--session-id", type=int, default=1)
    exp_cmd.add_argument("--claim-limit", type=int, default=30)
    exp_cmd.add_argument("--pair-limit", type=int, default=100)

    kappa_cmd = sub.add_parser("score-kappa", help="Compute Cohen's kappa.")
    kappa_cmd.add_argument("rater1_csv", type=Path)
    kappa_cmd.add_argument("rater2_csv", type=Path)

    rel_cmd = sub.add_parser(
        "score-relations",
        help="Score system relations vs annotated gold CSV.",
    )
    rel_cmd.add_argument("--session-id", type=int, default=1)
    rel_cmd.add_argument("gold_csv", type=Path)

    args = parser.parse_args()
    if args.command == "export":
        paths = export_audit_templates(
            session_id=args.session_id,
            claim_limit=args.claim_limit,
            pair_limit=args.pair_limit,
        )
        print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    elif args.command == "score-kappa":
        print(json.dumps(score_kappa_files(args.rater1_csv, args.rater2_csv), indent=2))
    elif args.command == "score-relations":
        result = score_relations_against_session(
            session_id=args.session_id,
            gold_csv=args.gold_csv,
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
