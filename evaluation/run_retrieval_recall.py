"""Measure survey retrieval recall against a published GNN-IDS survey via OpenAlex.

Why it exists: quantifies how many references cited by an independent survey appear
in ResearchLoop's discovered candidate pool.
Pipeline stage: Phase 7 retrieval recall evaluation script.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from sqlalchemy import select

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings, get_settings  # noqa: E402
from app.db import (  # noqa: E402
    Paper,
    ResearchSession,
    SessionPaper,
    create_db_engine,
    create_session_factory,
)
from app.search import (  # noqa: E402
    deduplicate_candidates,
    search_arxiv,
    search_openalex,
)
from evaluation.metrics import compute_retrieval_recall  # noqa: E402

OPENALEX_WORKS_URL = "https://api.openalex.org/works"
DEFAULT_SURVEY_QUERY = "survey graph neural networks network intrusion detection"


def _openalex_get_json(
    url: str,
    *,
    params: dict[str, str],
    cache_path: Path,
    timeout_seconds: float,
) -> dict[str, Any]:
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    with httpx.Client(timeout=timeout_seconds) as client:
        response = client.get(url, params=params)
        response.raise_for_status()
        payload = response.json()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    time.sleep(0.2)
    return payload


def fetch_survey_and_references(
    *,
    survey_query: str,
    survey_openalex_id: str | None,
    settings: Settings,
    max_refs: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Fetch a published survey work and its OpenAlex referenced_works metadata.

    Args:
        survey_query: Fallback search query when `survey_openalex_id` is omitted.
        survey_openalex_id: Optional explicit OpenAlex work ID (e.g. `W43...`).
        settings: Application configuration containing OpenAlex key and cache dir.
        max_refs: Maximum number of referenced works to resolve.

    Returns:
        Tuple of `(survey_metadata_dict, list_of_reference_dicts)`.

    Raises:
        RuntimeError: If no survey with OpenAlex references is found.
    """
    cache_dir = settings.data_dir / "cache" / "search"
    base_params: dict[str, str] = {}
    if settings.openalex_api_key:
        base_params["api_key"] = settings.openalex_api_key

    survey_work: dict[str, Any] | None = None
    if survey_openalex_id:
        wid = survey_openalex_id.rsplit("/", maxsplit=1)[-1]
        survey_work = _openalex_get_json(
            f"{OPENALEX_WORKS_URL}/{wid}",
            params=base_params,
            cache_path=cache_dir / f"survey_work_{wid}.json",
            timeout_seconds=settings.http_timeout_seconds,
        )
    else:
        search_params = {
            **base_params,
            "search": survey_query,
            "filter": "referenced_works_count:>10",
            "per-page": "10",
        }
        search_payload = _openalex_get_json(
            OPENALEX_WORKS_URL,
            params=search_params,
            cache_path=cache_dir / "survey_search_gnn_ids.json",
            timeout_seconds=settings.http_timeout_seconds,
        )
        for item in search_payload.get("results", []):
            refs = item.get("referenced_works") or []
            if len(refs) >= 10:
                survey_work = item
                break

    if survey_work is None:
        raise RuntimeError(
            "Could not locate a survey work with OpenAlex referenced_works."
        )

    ref_urls: list[str] = list(survey_work.get("referenced_works") or [])[:max_refs]
    ref_ids = [url.rsplit("/", maxsplit=1)[-1] for url in ref_urls]
    references: list[dict[str, Any]] = []

    for start in range(0, len(ref_ids), 25):
        batch_ids = ref_ids[start : start + 25]
        filter_val = "|".join(batch_ids)
        batch_payload = _openalex_get_json(
            OPENALEX_WORKS_URL,
            params={
                **base_params,
                "filter": f"openalex:{filter_val}",
                "per-page": "25",
                "select": "id,title,doi,publication_year,ids",
            },
            cache_path=cache_dir
            / (f"survey_refs_{survey_work['id'].rsplit('/', 1)[-1]}_{start}.json"),
            timeout_seconds=settings.http_timeout_seconds,
        )
        for work in batch_payload.get("results", []):
            arxiv_raw = (work.get("ids") or {}).get("arxiv")
            arxiv_id = (
                arxiv_raw.rsplit("/", maxsplit=1)[-1]
                if isinstance(arxiv_raw, str)
                else None
            )
            references.append(
                {
                    "openalex_id": work.get("id"),
                    "title": work.get("title"),
                    "doi": work.get("doi"),
                    "arxiv_id": arxiv_id,
                    "year": work.get("publication_year"),
                }
            )

    survey_meta = {
        "openalex_id": survey_work.get("id"),
        "title": survey_work.get("title"),
        "year": survey_work.get("publication_year"),
        "doi": survey_work.get("doi"),
        "total_referenced_works": len(survey_work.get("referenced_works") or []),
        "resolved_referenced_works": len(references),
    }
    return survey_meta, references


def run_retrieval_recall_check(
    *,
    session_id: int,
    survey_query: str,
    survey_openalex_id: str | None,
    settings: Settings,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare a session's stored candidate papers against a survey bibliography.

    Args:
        session_id: Target ResearchSession ID in PostgreSQL.
        survey_query: Query used when `survey_openalex_id` is omitted.
        survey_openalex_id: Explicit OpenAlex work ID for the reference survey.
        settings: Application Settings loaded from `.env`.
        results_dir: Optional output directory (`evaluation/results` by default).

    Returns:
        Dictionary written to `retrieval_recall.json`.

    Raises:
        ValueError: If `session_id` does not exist or has no papers.
    """
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    try:
        with session_factory() as db:
            session_row = db.get(ResearchSession, session_id)
            if session_row is None:
                raise ValueError(f"Session {session_id} not found.")
            papers = db.scalars(
                select(Paper)
                .join(SessionPaper, SessionPaper.paper_id == Paper.id)
                .where(SessionPaper.session_id == session_id)
                .order_by(SessionPaper.rank.asc())
            ).all()
            if not papers:
                raise ValueError(f"Session {session_id} has zero session papers.")

            discovered = [
                {
                    "id": p.id,
                    "title": p.title,
                    "doi": p.doi,
                    "arxiv_id": p.arxiv_id,
                    "openalex_id": p.openalex_id,
                    "extraction_status": p.extraction_status,
                }
                for p in papers
            ]
            question = session_row.question
    finally:
        engine.dispose()

    survey_meta, references = fetch_survey_and_references(
        survey_query=survey_query,
        survey_openalex_id=survey_openalex_id,
        settings=settings,
    )
    corpus_recall = compute_retrieval_recall(references, discovered)

    search_cache = settings.data_dir / "cache" / "search"
    queries_to_run = [question]
    candidate_pool: list[dict[str, Any]] = list(discovered)
    try:
        arxiv_hits = search_arxiv(
            question,
            max_results=30,
            cache_dir=search_cache,
            min_interval_seconds=settings.arxiv_min_interval_seconds,
            timeout_seconds=settings.http_timeout_seconds,
        )
        openalex_hits = search_openalex(
            question,
            max_results=30,
            api_key=settings.openalex_api_key,
            open_access_only=True,
            cache_dir=search_cache,
            min_interval_seconds=settings.openalex_min_interval_seconds,
            timeout_seconds=settings.http_timeout_seconds,
        )
        deduped = deduplicate_candidates(arxiv_hits + openalex_hits)
        for item in deduped:
            candidate_pool.append(
                {
                    "title": item.title,
                    "doi": item.doi,
                    "arxiv_id": item.arxiv_id,
                    "openalex_id": item.openalex_id,
                }
            )
    except Exception as exc:
        queries_to_run.append(f"discovery_warning:{exc}")

    discovery_recall = compute_retrieval_recall(references, candidate_pool)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(),
        "session_id": session_id,
        "session_question": question,
        "session_corpus_size": len(discovered),
        "discovery_pool_size": len(candidate_pool),
        "queries_evaluated": queries_to_run,
        "survey": survey_meta,
        "extracted_corpus_recall": corpus_recall["recall"],
        "extracted_matched_count": corpus_recall["matched_count"],
        "discovery_pool_recall": discovery_recall["recall"],
        "discovery_matched_count": discovery_recall["matched_count"],
        "total_references_checked": corpus_recall["total_references"],
        "extracted_matched_references": corpus_recall["matched_references"],
        "discovery_matched_references": discovery_recall["matched_references"],
        "missed_references_sample": discovery_recall["missed_references"][:15],
    }

    out_dir = results_dir or (PROJECT_ROOT / "evaluation" / "results")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "retrieval_recall.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    """CLI entrypoint for Phase 7 survey retrieval recall evaluation."""
    parser = argparse.ArgumentParser(
        description="Measure ResearchLoop discovery recall against a published survey.",
    )
    parser.add_argument("--session-id", type=int, default=1)
    parser.add_argument("--survey-query", type=str, default=DEFAULT_SURVEY_QUERY)
    parser.add_argument("--survey-openalex-id", type=str, default=None)
    args = parser.parse_args()

    settings = get_settings()
    payload = run_retrieval_recall_check(
        session_id=args.session_id,
        survey_query=args.survey_query,
        survey_openalex_id=args.survey_openalex_id,
        settings=settings,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
