"""Model Context Protocol (MCP v2) server wrapping ResearchLoop search and corpus.

Why it exists: exposes academic search, verified claims, and gaps to MCP clients.
Pipeline stage: optional Phase 6 tool interface built with mcp>=2,<3 MCPServer.
"""

import argparse
from typing import Any

from mcp.server import MCPServer
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.db import Claim, Paper, create_db_engine, create_session_factory
from app.gaps import list_session_gaps
from app.search import (
    SearchError,
    deduplicate_candidates,
    search_arxiv,
    search_openalex,
)

mcp = MCPServer("ResearchLoop")


def _session_factory():
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    return engine, create_session_factory(engine)


@mcp.tool()
def search_literature(query: str, max_results: int = 10) -> dict[str, Any]:
    """Search arXiv and OpenAlex for open-access papers and deduplicate results."""
    settings = get_settings()
    cache_dir = settings.data_dir / "cache" / "search"
    candidates = []
    errors: list[str] = []

    try:
        candidates.extend(
            search_arxiv(
                query,
                max_results=max_results,
                cache_dir=cache_dir,
                min_interval_seconds=settings.arxiv_min_interval_seconds,
                timeout_seconds=settings.http_timeout_seconds,
            )
        )
    except SearchError as exc:
        errors.append(f"arxiv: {exc}")

    try:
        candidates.extend(
            search_openalex(
                query,
                max_results=max_results,
                api_key=settings.openalex_api_key,
                cache_dir=cache_dir,
                min_interval_seconds=settings.openalex_min_interval_seconds,
                timeout_seconds=settings.http_timeout_seconds,
            )
        )
    except SearchError as exc:
        errors.append(f"openalex: {exc}")

    deduplicated = deduplicate_candidates(candidates)
    return {
        "query": query,
        "count": len(deduplicated),
        "errors": errors,
        "papers": [item.model_dump() for item in deduplicated[:max_results]],
    }


@mcp.tool()
def get_verified_claims(
    session_id: int,
    verified_only: bool = True,
) -> list[dict[str, Any]]:
    """Fetch quote-verified claims for a ResearchLoop session from PostgreSQL."""
    engine, session_factory = _session_factory()
    try:
        with session_factory() as db:
            stmt = (
                select(Claim, Paper.title)
                .join(Paper, Paper.id == Claim.paper_id)
                .where(Claim.session_id == session_id)
                .order_by(Claim.id.asc())
            )
            if verified_only:
                stmt = stmt.where(Claim.verified.is_(True))
            return [
                {
                    "id": claim.id,
                    "paper_id": claim.paper_id,
                    "paper_title": title,
                    "page_number": claim.page_number,
                    "claim_type": claim.claim_type,
                    "claim_text": claim.claim_text,
                    "quote": claim.quote,
                    "verified": claim.verified,
                }
                for claim, title in db.execute(stmt).all()
            ]
    finally:
        engine.dispose()


@mcp.tool()
def get_candidate_gaps(session_id: int) -> dict[str, Any]:
    """Return the method x dataset matrix and counter-searched gaps for a session."""
    settings = get_settings()
    engine, session_factory = _session_factory()
    try:
        with session_factory() as db:
            return list_session_gaps(db, session_id, settings).model_dump()
    finally:
        engine.dispose()


@mcp.tool()
def get_paper_pages(paper_id: int) -> dict[str, Any]:
    """Return paper metadata and extracted 1-indexed page text for a stored paper."""
    engine, session_factory = _session_factory()
    try:
        with session_factory() as db:
            paper = db.scalars(
                select(Paper)
                .options(selectinload(Paper.pages))
                .where(Paper.id == paper_id)
            ).first()
            if paper is None:
                return {"error": f"Paper {paper_id} not found."}
            return {
                "id": paper.id,
                "title": paper.title,
                "authors": paper.authors,
                "year": paper.year,
                "doi": paper.doi,
                "arxiv_id": paper.arxiv_id,
                "page_count": paper.page_count,
                "pages": [
                    {
                        "page_number": page.page_number,
                        "char_count": page.char_count,
                        "text": page.text,
                    }
                    for page in paper.pages
                ],
            }
    finally:
        engine.dispose()


def main() -> None:
    """CLI entrypoint running the ResearchLoop MCPServer over stdio or HTTP."""
    parser = argparse.ArgumentParser(description="ResearchLoop MCP v2 Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    if args.transport == "streamable-http":
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
