"""Academic paper search, OpenAlex abstract rebuilding, deduplication, and ingestion.

Why it exists: discovers open-access papers from arXiv and OpenAlex without duplicates.
Pipeline stage: Phase 1 discovery storing Paper and PaperPage rows in PostgreSQL.
"""

import hashlib
import json
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path

import feedparser
import httpx
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.config import Settings
from app.db import Paper, PaperPage, ResearchSession, SessionPaper
from app.pdf import PDFError, ScannedPDFError, download_pdf, extract_pages
from app.schemas import (
    DiscoverRequest,
    DiscoverResponse,
    PageText,
    PaperCandidate,
    PaperFailure,
    PaperSummary,
)

logger = logging.getLogger(__name__)

ARXIV_API_URL = "https://export.arxiv.org/api/query"
OPENALEX_WORKS_URL = "https://api.openalex.org/works"
OPENALEX_SELECT_FIELDS = (
    "id,doi,display_name,publication_year,authorships,"
    "abstract_inverted_index,best_oa_location,open_access,"
    "primary_location,locations,ids"
)
USER_AGENT = "ResearchLoop/0.1 (academic-research-tool)"

_ARXIV_LOCK = threading.Lock()
_LAST_ARXIV_REQUEST_AT = 0.0
_OPENALEX_LOCK = threading.Lock()
_LAST_OPENALEX_REQUEST_AT = 0.0

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "using",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
    }
)


class SearchError(Exception):
    """Base exception for academic search API failures."""


class SearchRateLimitError(SearchError):
    """Raised when an academic search API keeps returning HTTP 429."""


def normalize_title(title: str) -> str:
    """Normalize a paper title for cross-source deduplication.

    Args:
        title: Raw title string from arXiv or OpenAlex.

    Returns:
        Lowercased alphanumeric title collapsed to single spaces.

    Raises:
        None.
    """
    normalized = unicodedata.normalize("NFKC", title).lower()
    cleaned = re.sub(r"[^a-z0-9]+", " ", normalized)
    return " ".join(cleaned.split())[:512]


def normalize_doi(raw_doi: str | None) -> str | None:
    """Normalize a DOI string by stripping URL prefixes and lowercasing.

    Args:
        raw_doi: Raw DOI string or URL (for example, https://doi.org/10.1234/ABC).

    Returns:
        Lowercase canonical DOI string, or None when empty.

    Raises:
        None.
    """
    if not raw_doi:
        return None
    cleaned = raw_doi.strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
    ):
        if cleaned.lower().startswith(prefix):
            cleaned = cleaned[len(prefix) :]
            break
    cleaned = cleaned.strip().lower()
    return cleaned or None


def normalize_arxiv_id(raw_id: str | None) -> str | None:
    """Extract a canonical unversioned arXiv identifier from a URL or ID string.

    Args:
        raw_id: Raw arXiv URL, CURIE, or identifier (for example, 2103.16329v2).

    Returns:
        Canonical arXiv ID without version suffix, or None if not recognized.

    Raises:
        None.
    """
    if not raw_id:
        return None
    text = raw_id.strip()
    match = re.search(
        r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)?([0-9]{4}\.[0-9]{4,5}|[a-z\-]+/[0-9]{7})(?:v[0-9]+)?",
        text,
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    return match.group(1).lower()


def normalize_openalex_id(raw_id: str | None) -> str | None:
    """Normalize an OpenAlex work ID by stripping the openalex.org URI prefix.

    Args:
        raw_id: Full OpenAlex URI or short W-prefixed identifier.

    Returns:
        Canonical OpenAlex work identifier (for example, W3208773001), or None.

    Raises:
        None.
    """
    if not raw_id:
        return None
    cleaned = raw_id.strip()
    prefix = "https://openalex.org/"
    if cleaned.lower().startswith(prefix):
        cleaned = cleaned[len(prefix) :]
    return cleaned or None


def rebuild_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Reconstruct plaintext abstract from OpenAlex's word-position inverted index.

    Args:
        inverted_index: Mapping from token string to list of 0-based word positions.

    Returns:
        Reassembled abstract text, or an empty string if inverted_index is empty.

    Raises:
        None.
    """
    if not inverted_index:
        return ""
    word_positions: list[tuple[int, str]] = []
    for word, positions in inverted_index.items():
        for position in positions:
            word_positions.append((position, word))
    word_positions.sort(key=lambda item: item[0])
    return " ".join(word for _, word in word_positions)


def build_arxiv_query(query: str) -> str:
    """Convert a natural-language question into an arXiv API boolean query.

    Args:
        query: Research question or already-formatted arXiv search_query string.

    Returns:
        arXiv search_query string using all: prefixes unless already structured.

    Raises:
        None.
    """
    stripped = query.strip()
    if any(
        token in stripped for token in ("all:", "ti:", "au:", "abs:", "cat:", " AND ")
    ):
        return stripped

    tokens = re.findall(r"[A-Za-z0-9\-]+", stripped.lower())
    content_terms = [
        token for token in tokens if len(token) >= 2 and token not in _STOPWORDS
    ]
    terms = content_terms[:8] if content_terms else tokens[:6]
    if not terms:
        return f"all:{stripped}"
    return " AND ".join(f"all:{term}" for term in terms)


def _throttle_arxiv(
    min_interval_seconds: float,
    *,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    global _LAST_ARXIV_REQUEST_AT
    if min_interval_seconds <= 0:
        return
    with _ARXIV_LOCK:
        now = clock_fn()
        elapsed = now - _LAST_ARXIV_REQUEST_AT
        if _LAST_ARXIV_REQUEST_AT > 0 and elapsed < min_interval_seconds:
            sleep_fn(min_interval_seconds - elapsed)
        _LAST_ARXIV_REQUEST_AT = clock_fn()


def _throttle_openalex(
    min_interval_seconds: float,
    *,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    global _LAST_OPENALEX_REQUEST_AT
    if min_interval_seconds <= 0:
        return
    with _OPENALEX_LOCK:
        now = clock_fn()
        elapsed = now - _LAST_OPENALEX_REQUEST_AT
        if _LAST_OPENALEX_REQUEST_AT > 0 and elapsed < min_interval_seconds:
            sleep_fn(min_interval_seconds - elapsed)
        _LAST_OPENALEX_REQUEST_AT = clock_fn()


def _cache_file(
    cache_dir: Path | None, namespace: str, payload: dict[str, object]
) -> Path | None:
    if cache_dir is None:
        return None
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return cache_dir / namespace / f"{digest}.json"


def _read_cached_candidates(path: Path | None) -> list[PaperCandidate] | None:
    if path is None or not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [PaperCandidate.model_validate(item) for item in raw]


def _write_cached_candidates(
    path: Path | None, candidates: list[PaperCandidate]
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = [candidate.model_dump() for candidate in candidates]
    path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")


def _parse_retry_after(header_value: str | None, fallback: float) -> float:
    if not header_value:
        return fallback
    try:
        return max(1.0, min(float(header_value.strip()), 15.0))
    except ValueError:
        return fallback


def search_arxiv(
    query: str,
    *,
    max_results: int = 25,
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
    min_interval_seconds: float = 3.0,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[PaperCandidate]:
    """Query the arXiv Atom API respecting the 1-request-per-3-seconds policy.

    Args:
        query: Research question or arXiv query expression.
        max_results: Maximum number of results to request from arXiv.
        client: Optional shared httpx.Client for tests or connection reuse.
        cache_dir: Optional directory for caching parsed search results on disk.
        min_interval_seconds: Minimum delay between sequential arXiv API requests.
        timeout_seconds: HTTP timeout in seconds.
        max_retries: Number of retries for HTTP 429 or 503 responses.
        clock_fn: Monotonic clock function (injectable for deterministic tests).
        sleep_fn: Sleep function (injectable for deterministic tests).

    Returns:
        List of normalized PaperCandidate items from arXiv.

    Raises:
        SearchRateLimitError: If arXiv continues returning HTTP 429 after retries.
        SearchError: If the HTTP request fails or returns unparseable Atom XML.
    """
    arxiv_query = build_arxiv_query(query)
    cache_path = _cache_file(
        cache_dir,
        "arxiv",
        {"query": arxiv_query, "max_results": max_results},
    )
    cached = _read_cached_candidates(cache_path)
    if cached is not None:
        return cached

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        xml_body = _fetch_with_backoff(
            active_client,
            ARXIV_API_URL,
            params={
                "search_query": arxiv_query,
                "start": 0,
                "max_results": max_results,
            },
            source_name="arXiv",
            throttle_fn=lambda: _throttle_arxiv(
                min_interval_seconds,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
            ),
            max_retries=max_retries,
            base_backoff=max(3.0, min_interval_seconds),
            sleep_fn=sleep_fn,
        )
    finally:
        if owns_client:
            active_client.close()

    candidates = _parse_arxiv_feed(xml_body)
    _write_cached_candidates(cache_path, candidates)
    return candidates


def _parse_arxiv_feed(xml_body: str) -> list[PaperCandidate]:
    feed = feedparser.parse(xml_body)
    if getattr(feed, "bozo", False) and not feed.entries:
        raise SearchError(f"Malformed arXiv Atom XML: {feed.bozo_exception}")

    candidates: list[PaperCandidate] = []
    for entry in feed.entries:
        arxiv_id = normalize_arxiv_id(getattr(entry, "id", None))
        title = " ".join(str(getattr(entry, "title", "")).split())
        if not title:
            continue

        abstract = " ".join(str(getattr(entry, "summary", "")).split())
        authors = [
            " ".join(str(author.get("name", "")).split())
            for author in getattr(entry, "authors", [])
            if author.get("name")
        ]
        year = _extract_arxiv_year(entry)
        doi = normalize_doi(getattr(entry, "arxiv_doi", None))
        pdf_url = _extract_arxiv_pdf_url(entry, arxiv_id)

        candidates.append(
            PaperCandidate(
                title=title,
                authors=authors,
                year=year,
                abstract=abstract,
                doi=doi,
                arxiv_id=arxiv_id,
                pdf_url=pdf_url,
                source="arxiv",
            )
        )
    return candidates


def _extract_arxiv_year(entry: object) -> int | None:
    published_parsed = getattr(entry, "published_parsed", None)
    if published_parsed is not None:
        return int(published_parsed.tm_year)
    published = str(getattr(entry, "published", ""))
    if len(published) >= 4 and published[:4].isdigit():
        return int(published[:4])
    return None


def _extract_arxiv_pdf_url(entry: object, arxiv_id: str | None) -> str | None:
    for link in getattr(entry, "links", []):
        if link.get("type") == "application/pdf" and link.get("href"):
            href = str(link["href"]).replace("http://arxiv.org/", "https://arxiv.org/")
            return href
    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    return None


def search_openalex(
    query: str,
    *,
    max_results: int = 25,
    api_key: str = "",
    open_access_only: bool = True,
    client: httpx.Client | None = None,
    cache_dir: Path | None = None,
    min_interval_seconds: float = 0.2,
    timeout_seconds: float = 30.0,
    max_retries: int = 2,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> list[PaperCandidate]:
    """Query the OpenAlex Works API, rebuild inverted abstracts, and cache results.

    Args:
        query: Search query string.
        max_results: Number of works to fetch (1 to 100 per page).
        api_key: Optional OpenAlex API key (not included in disk cache keys).
        open_access_only: Whether to filter to open-access works (is_oa:true).
        client: Optional shared httpx.Client.
        cache_dir: Directory where OpenAlex search results are cached on disk.
        min_interval_seconds: Minimum delay between OpenAlex calls.
        timeout_seconds: HTTP timeout in seconds.
        max_retries: Number of retries for HTTP 429 or 503 responses.
        clock_fn: Monotonic clock function.
        sleep_fn: Sleep function.

    Returns:
        List of normalized PaperCandidate items from OpenAlex.

    Raises:
        SearchRateLimitError: If OpenAlex returns HTTP 429 after retries.
        SearchError: If the HTTP request fails or returns invalid JSON.
    """
    per_page = max(1, min(max_results, 100))
    cache_path = _cache_file(
        cache_dir,
        "openalex",
        {
            "query": query.strip(),
            "per_page": per_page,
            "open_access_only": open_access_only,
        },
    )
    cached = _read_cached_candidates(cache_path)
    if cached is not None:
        return cached

    params: dict[str, str | int] = {
        "search": query.strip(),
        "per_page": per_page,
        "select": OPENALEX_SELECT_FIELDS,
    }
    if open_access_only:
        params["filter"] = "is_oa:true"
    if api_key.strip():
        params["api_key"] = api_key.strip()

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        raw_body = _fetch_with_backoff(
            active_client,
            OPENALEX_WORKS_URL,
            params=params,
            source_name="OpenAlex",
            throttle_fn=lambda: _throttle_openalex(
                min_interval_seconds,
                clock_fn=clock_fn,
                sleep_fn=sleep_fn,
            ),
            max_retries=max_retries,
            base_backoff=1.5,
            sleep_fn=sleep_fn,
        )
    finally:
        if owns_client:
            active_client.close()

    try:
        payload = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise SearchError(f"Invalid JSON returned by OpenAlex: {exc}") from exc

    results = payload.get("results")
    if not isinstance(results, list):
        raise SearchError("Unexpected OpenAlex response shape: missing 'results' list.")

    candidates = [_parse_openalex_work(work) for work in results]
    candidates = [item for item in candidates if item is not None]
    _write_cached_candidates(cache_path, candidates)
    return candidates


def _parse_openalex_work(work: dict[str, object]) -> PaperCandidate | None:
    title = " ".join(str(work.get("display_name") or "").split())
    if not title:
        return None

    ids_dict = work.get("ids") if isinstance(work.get("ids"), dict) else {}
    openalex_id = normalize_openalex_id(str(work.get("id") or ""))
    doi = normalize_doi(str(work.get("doi") or ids_dict.get("doi") or ""))
    arxiv_id = _extract_openalex_arxiv_id(work, ids_dict)

    authorships = work.get("authorships") or []
    authors: list[str] = []
    if isinstance(authorships, list):
        for entry in authorships:
            if not isinstance(entry, dict):
                continue
            author_obj = entry.get("author")
            if isinstance(author_obj, dict) and author_obj.get("display_name"):
                authors.append(" ".join(str(author_obj["display_name"]).split()))

    raw_year = work.get("publication_year")
    year = int(raw_year) if isinstance(raw_year, int) else None
    abstract = rebuild_abstract(
        work.get("abstract_inverted_index")
        if isinstance(work.get("abstract_inverted_index"), dict)
        else None
    )
    pdf_url = _extract_openalex_pdf_url(work, arxiv_id)

    return PaperCandidate(
        title=title,
        authors=authors,
        year=year,
        abstract=abstract,
        doi=doi,
        arxiv_id=arxiv_id,
        openalex_id=openalex_id,
        pdf_url=pdf_url,
        source="openalex",
    )


def _extract_openalex_arxiv_id(
    work: dict[str, object],
    ids_dict: dict[str, object],
) -> str | None:
    arxiv_from_ids = normalize_arxiv_id(
        str(ids_dict.get("arxiv")) if ids_dict.get("arxiv") else None
    )
    if arxiv_from_ids:
        return arxiv_from_ids

    locations = work.get("locations")
    if isinstance(locations, list):
        for loc in locations:
            if not isinstance(loc, dict):
                continue
            for field in ("pdf_url", "landing_page_url"):
                found = normalize_arxiv_id(
                    str(loc.get(field)) if loc.get(field) else None
                )
                if found:
                    return found
    return None


def _extract_openalex_pdf_url(
    work: dict[str, object],
    arxiv_id: str | None,
) -> str | None:
    best_oa = work.get("best_oa_location")
    if isinstance(best_oa, dict) and best_oa.get("pdf_url"):
        return str(best_oa["pdf_url"])

    # Fall back through all OA locations because publisher OA pages may omit pdf_url
    # even when a repository copy (such as arXiv or PMC) has a direct PDF link.
    locations = work.get("locations")
    if isinstance(locations, list):
        for loc in locations:
            if isinstance(loc, dict) and loc.get("pdf_url"):
                return str(loc["pdf_url"])

    primary = work.get("primary_location")
    if isinstance(primary, dict) and primary.get("pdf_url"):
        return str(primary["pdf_url"])

    open_access = work.get("open_access")
    if isinstance(open_access, dict) and open_access.get("oa_url"):
        oa_url = str(open_access["oa_url"])
        if oa_url.lower().endswith(".pdf") or "arxiv.org/pdf/" in oa_url.lower():
            return oa_url

    if arxiv_id:
        return f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    return None


def _fetch_with_backoff(
    client: httpx.Client,
    url: str,
    *,
    params: dict[str, str | int],
    source_name: str,
    throttle_fn: Callable[[], None],
    max_retries: int,
    base_backoff: float,
    sleep_fn: Callable[[float], None],
) -> str:
    for attempt in range(max_retries + 1):
        throttle_fn()
        try:
            response = client.get(url, params=params)
        except httpx.HTTPError as exc:
            if attempt < max_retries:
                sleep_fn(base_backoff * (attempt + 1))
                continue
            raise SearchError(f"{source_name} network error: {exc}") from exc

        if response.status_code == 429:
            if attempt < max_retries:
                wait_s = _parse_retry_after(
                    response.headers.get("Retry-After"),
                    fallback=base_backoff * (attempt + 1),
                )
                sleep_fn(wait_s)
                continue
            raise SearchRateLimitError(
                f"{source_name} returned HTTP 429 rate limit exceeded."
            )

        if response.status_code >= 500:
            if attempt < max_retries:
                sleep_fn(base_backoff * (attempt + 1))
                continue
            raise SearchError(f"{source_name} server error HTTP {response.status_code}")

        if response.status_code >= 400:
            raise SearchError(
                f"{source_name} request rejected with HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
        return response.text

    raise SearchRateLimitError(f"{source_name} exhausted retries.")


def deduplicate_candidates(candidates: list[PaperCandidate]) -> list[PaperCandidate]:
    """Merge duplicate papers across arXiv and OpenAlex by ID or normalized title.

    Args:
        candidates: Raw list of PaperCandidate records from search sources.

    Returns:
        Deduplicated list of PaperCandidate items preserving order of first appearance.

    Raises:
        None.
    """
    unique: list[PaperCandidate] = []
    by_doi: dict[str, int] = {}
    by_arxiv: dict[str, int] = {}
    by_openalex: dict[str, int] = {}
    by_title: dict[str, int] = {}

    for candidate in candidates:
        title_key = normalize_title(candidate.title)
        existing_idx = _find_matching_index(
            candidate,
            title_key=title_key,
            by_doi=by_doi,
            by_arxiv=by_arxiv,
            by_openalex=by_openalex,
            by_title=by_title,
            unique=unique,
        )

        if existing_idx is None:
            idx = len(unique)
            unique.append(candidate.model_copy())
            _index_candidate(
                unique[idx],
                idx,
                title_key=title_key,
                by_doi=by_doi,
                by_arxiv=by_arxiv,
                by_openalex=by_openalex,
                by_title=by_title,
            )
            continue

        merged = _merge_candidate(unique[existing_idx], candidate)
        unique[existing_idx] = merged
        _index_candidate(
            merged,
            existing_idx,
            title_key=title_key,
            by_doi=by_doi,
            by_arxiv=by_arxiv,
            by_openalex=by_openalex,
            by_title=by_title,
        )

    return unique


def _find_matching_index(
    candidate: PaperCandidate,
    *,
    title_key: str,
    by_doi: dict[str, int],
    by_arxiv: dict[str, int],
    by_openalex: dict[str, int],
    by_title: dict[str, int],
    unique: list[PaperCandidate],
) -> int | None:
    if candidate.doi and candidate.doi in by_doi:
        return by_doi[candidate.doi]
    if candidate.arxiv_id and candidate.arxiv_id in by_arxiv:
        return by_arxiv[candidate.arxiv_id]
    if candidate.openalex_id and candidate.openalex_id in by_openalex:
        return by_openalex[candidate.openalex_id]
    if title_key and title_key in by_title:
        idx = by_title[title_key]
        existing_year = unique[idx].year
        if (
            existing_year is None
            or candidate.year is None
            or existing_year == candidate.year
        ):
            return idx
    return None


def _index_candidate(
    candidate: PaperCandidate,
    idx: int,
    *,
    title_key: str,
    by_doi: dict[str, int],
    by_arxiv: dict[str, int],
    by_openalex: dict[str, int],
    by_title: dict[str, int],
) -> None:
    if candidate.doi:
        by_doi[candidate.doi] = idx
    if candidate.arxiv_id:
        by_arxiv[candidate.arxiv_id] = idx
    if candidate.openalex_id:
        by_openalex[candidate.openalex_id] = idx
    if title_key:
        by_title[title_key] = idx


def _merge_candidate(
    existing: PaperCandidate,
    incoming: PaperCandidate,
) -> PaperCandidate:
    combined_source = existing.source
    if existing.source != incoming.source:
        combined_source = "both"

    best_abstract = (
        existing.abstract
        if len(existing.abstract) >= len(incoming.abstract)
        else incoming.abstract
    )
    best_authors = (
        existing.authors
        if len(existing.authors) >= len(incoming.authors)
        else incoming.authors
    )
    return PaperCandidate(
        title=existing.title,
        authors=best_authors,
        year=existing.year or incoming.year,
        abstract=best_abstract,
        doi=existing.doi or incoming.doi,
        arxiv_id=existing.arxiv_id or incoming.arxiv_id,
        openalex_id=existing.openalex_id or incoming.openalex_id,
        pdf_url=existing.pdf_url or incoming.pdf_url,
        source=combined_source,
    )


def _find_existing_paper(db: Session, candidate: PaperCandidate) -> Paper | None:
    filters = []
    if candidate.doi:
        filters.append(Paper.doi == candidate.doi)
    if candidate.arxiv_id:
        filters.append(Paper.arxiv_id == candidate.arxiv_id)
    if candidate.openalex_id:
        filters.append(Paper.openalex_id == candidate.openalex_id)
    if filters:
        found = db.scalars(select(Paper).where(or_(*filters))).first()
        if found is not None:
            return found

    title_key = normalize_title(candidate.title)
    if not title_key:
        return None
    stmt = select(Paper).where(Paper.normalized_title == title_key)
    for paper in db.scalars(stmt).all():
        if paper.year is None or candidate.year is None or paper.year == candidate.year:
            return paper
    return None


def _paper_filename(candidate: PaperCandidate) -> str:
    if candidate.arxiv_id:
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", candidate.arxiv_id)
        return f"arxiv_{safe}.pdf"
    if candidate.openalex_id:
        safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", candidate.openalex_id)
        return f"openalex_{safe}.pdf"
    digest = hashlib.sha256(
        normalize_title(candidate.title).encode("utf-8")
    ).hexdigest()[:16]
    return f"paper_{digest}.pdf"


def discover_and_extract_papers(
    db: Session,
    request: DiscoverRequest,
    settings: Settings,
    *,
    arxiv_search_fn: Callable[..., list[PaperCandidate]] = search_arxiv,
    openalex_search_fn: Callable[..., list[PaperCandidate]] = search_openalex,
    download_fn: Callable[..., Path] = download_pdf,
    extract_fn: Callable[..., list[PageText]] = extract_pages,
) -> DiscoverResponse:
    """Search arXiv and OpenAlex, deduplicate, download PDFs, and store page text.

    Args:
        db: Open SQLAlchemy session for storing session, paper, and page rows.
        request: Discovery parameters including research question and target count.
        settings: Application configuration containing API keys, paths, and limits.
        arxiv_search_fn: Callable implementing arXiv search (overrideable in tests).
        openalex_search_fn: Callable implementing OpenAlex search.
        download_fn: Callable downloading a PDF to disk.
        extract_fn: Callable extracting 1-indexed pages from a local PDF.

    Returns:
        DiscoverResponse detailing stored extracted papers and explicit failures.

    Raises:
        SearchError: If every search backend fails and zero candidates are found.
    """
    queries = [q.strip() for q in (request.queries or [request.question]) if q.strip()]
    if not queries:
        queries = [request.question.strip()]

    research_session = ResearchSession(
        question=request.question.strip(),
        status="discovering",
    )
    db.add(research_session)
    db.commit()
    db.refresh(research_session)

    cache_dir = settings.data_dir / "cache" / "search"
    pdf_dir = settings.data_dir / "pdfs"
    raw_candidates: list[PaperCandidate] = []
    failures: list[PaperFailure] = []
    successful_searches = 0

    for query in queries:
        try:
            arxiv_results = arxiv_search_fn(
                query,
                max_results=request.max_results_per_source,
                cache_dir=cache_dir,
                min_interval_seconds=settings.arxiv_min_interval_seconds,
                timeout_seconds=settings.http_timeout_seconds,
            )
            raw_candidates.extend(arxiv_results)
            successful_searches += 1
        except SearchError as exc:
            logger.warning("arXiv search failed for query '%s': %s", query, exc)
            failures.append(
                PaperFailure(stage="search:arxiv", target=query, reason=str(exc))
            )

        try:
            openalex_results = openalex_search_fn(
                query,
                max_results=request.max_results_per_source,
                api_key=settings.openalex_api_key,
                cache_dir=cache_dir,
                min_interval_seconds=settings.openalex_min_interval_seconds,
                timeout_seconds=settings.http_timeout_seconds,
            )
            raw_candidates.extend(openalex_results)
            successful_searches += 1
        except SearchError as exc:
            logger.warning("OpenAlex search failed for query '%s': %s", query, exc)
            failures.append(
                PaperFailure(stage="search:openalex", target=query, reason=str(exc))
            )

    if successful_searches == 0:
        research_session.status = "failed"
        db.commit()
        raise SearchError(
            "All search backends failed: "
            + "; ".join(f"{item.stage}: {item.reason}" for item in failures)
        )

    deduplicated = deduplicate_candidates(raw_candidates)
    # Process candidates with PDF URLs first while preserving search relevance order.
    ordered_candidates = sorted(
        deduplicated,
        key=lambda item: 0 if item.pdf_url else 1,
    )

    stored_papers: list[Paper] = []
    seen_paper_ids: set[int] = set()
    for candidate in ordered_candidates:
        if len(stored_papers) >= request.target_papers:
            break

        paper, failure = _ingest_candidate(
            db,
            candidate,
            pdf_dir=pdf_dir,
            settings=settings,
            download_fn=download_fn,
            extract_fn=extract_fn,
        )
        if failure is not None:
            failures.append(failure)
            continue

        if paper is not None and paper.id not in seen_paper_ids:
            seen_paper_ids.add(paper.id)
            link = SessionPaper(
                session_id=research_session.id,
                paper_id=paper.id,
                rank=len(stored_papers) + 1,
                approved=False,
            )
            db.add(link)
            stored_papers.append(paper)

    research_session.status = "papers_discovered"
    db.commit()

    return DiscoverResponse(
        session_id=research_session.id,
        question=research_session.question,
        queries=queries,
        candidates_found=len(raw_candidates),
        deduplicated_count=len(deduplicated),
        papers_extracted=len(stored_papers),
        failures=failures,
        papers=[PaperSummary.model_validate(paper) for paper in stored_papers],
    )


def _ingest_candidate(
    db: Session,
    candidate: PaperCandidate,
    *,
    pdf_dir: Path,
    settings: Settings,
    download_fn: Callable[..., Path],
    extract_fn: Callable[..., list[PageText]],
) -> tuple[Paper | None, PaperFailure | None]:
    existing = _find_existing_paper(db, candidate)
    if existing is not None:
        if existing.extraction_status == "extracted" and existing.page_count > 0:
            _backfill_paper_metadata(existing, candidate)
            return existing, None
        has_new_pdf_url = bool(
            candidate.pdf_url and candidate.pdf_url != existing.pdf_url
        )
        if existing.extraction_status == "failed_scanned" or (
            existing.extraction_status.startswith("failed_") and not has_new_pdf_url
        ):
            return None, PaperFailure(
                stage="cached_failure",
                target=existing.title,
                reason=existing.extraction_error or existing.extraction_status,
            )
        if has_new_pdf_url:
            existing.pdf_url = candidate.pdf_url
        existing.pages.clear()

    paper = existing or Paper(
        title=candidate.title,
        normalized_title=normalize_title(candidate.title),
        authors=candidate.authors,
        year=candidate.year,
        abstract=candidate.abstract,
        doi=candidate.doi,
        arxiv_id=candidate.arxiv_id,
        openalex_id=candidate.openalex_id,
        source=candidate.source,
        pdf_url=candidate.pdf_url,
    )
    if existing is None:
        db.add(paper)
        db.flush()

    dest_path = pdf_dir / _paper_filename(candidate)
    try:
        local_pdf = download_fn(
            candidate.pdf_url,
            dest_path,
            timeout_seconds=settings.http_timeout_seconds,
            max_bytes=settings.pdf_max_bytes,
        )
        pages = extract_fn(
            local_pdf,
            min_total_chars=settings.scanned_pdf_min_chars,
        )
    except PDFError as exc:
        status_label = (
            "failed_scanned" if isinstance(exc, ScannedPDFError) else "failed_pdf"
        )
        logger.warning("Skipping paper '%s': %s", candidate.title, exc)
        paper.extraction_status = status_label
        paper.extraction_error = str(exc)
        db.flush()
        return None, PaperFailure(
            stage="pdf",
            target=candidate.title,
            reason=str(exc),
        )

    paper.pdf_path = str(local_pdf)
    paper.page_count = len(pages)
    paper.extraction_status = "extracted"
    paper.extraction_error = None
    for page in pages:
        db.add(
            PaperPage(
                paper_id=paper.id,
                page_number=page.page_number,
                text=page.text,
                char_count=page.char_count,
            )
        )
    db.flush()
    return paper, None


def _backfill_paper_metadata(paper: Paper, candidate: PaperCandidate) -> None:
    if not paper.doi and candidate.doi:
        paper.doi = candidate.doi
    if not paper.arxiv_id and candidate.arxiv_id:
        paper.arxiv_id = candidate.arxiv_id
    if not paper.openalex_id and candidate.openalex_id:
        paper.openalex_id = candidate.openalex_id
    if not paper.abstract and candidate.abstract:
        paper.abstract = candidate.abstract
    if paper.source != candidate.source and paper.source != "both":
        paper.source = "both"


def search_and_store_candidates(
    db: Session,
    session_id: int,
    queries: list[str],
    settings: Settings,
    *,
    max_results_per_source: int = 25,
    arxiv_search_fn: Callable[..., list[PaperCandidate]] = search_arxiv,
    openalex_search_fn: Callable[..., list[PaperCandidate]] = search_openalex,
) -> tuple[list[Paper], list[PaperFailure]]:
    """Search arXiv and OpenAlex, deduplicate, and save unextracted candidates.

    Args:
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID receiving discovered candidate papers.
        queries: Approved search queries to run.
        settings: Application configuration with API keys and intervals.
        max_results_per_source: Max candidates requested per query and source.
        arxiv_search_fn: arXiv search callable (overrideable in tests).
        openalex_search_fn: OpenAlex search callable (overrideable in tests).

    Returns:
        Tuple of (stored candidate Paper rows linked to session, search failures).

    Raises:
        SearchError: If every search backend call fails.
    """
    research_session = db.get(ResearchSession, session_id)
    if research_session is None:
        raise SearchError(f"Session {session_id} not found.")

    clean_queries = [q.strip() for q in queries if q.strip()] or [
        research_session.question
    ]
    cache_dir = settings.data_dir / "cache" / "search"
    raw_candidates: list[PaperCandidate] = []
    failures: list[PaperFailure] = []
    successful_searches = 0

    for query in clean_queries:
        try:
            raw_candidates.extend(
                arxiv_search_fn(
                    query,
                    max_results=max_results_per_source,
                    cache_dir=cache_dir,
                    min_interval_seconds=settings.arxiv_min_interval_seconds,
                    timeout_seconds=settings.http_timeout_seconds,
                )
            )
            successful_searches += 1
        except SearchError as exc:
            logger.warning("arXiv search failed for query '%s': %s", query, exc)
            failures.append(
                PaperFailure(stage="search:arxiv", target=query, reason=str(exc))
            )

        try:
            raw_candidates.extend(
                openalex_search_fn(
                    query,
                    max_results=max_results_per_source,
                    api_key=settings.openalex_api_key,
                    cache_dir=cache_dir,
                    min_interval_seconds=settings.openalex_min_interval_seconds,
                    timeout_seconds=settings.http_timeout_seconds,
                )
            )
            successful_searches += 1
        except SearchError as exc:
            logger.warning("OpenAlex search failed for query '%s': %s", query, exc)
            failures.append(
                PaperFailure(stage="search:openalex", target=query, reason=str(exc))
            )

    if successful_searches == 0:
        raise SearchError(
            "All search backends failed: "
            + "; ".join(f"{item.stage}: {item.reason}" for item in failures)
        )

    deduplicated = deduplicate_candidates(raw_candidates)
    ordered = sorted(deduplicated, key=lambda item: 0 if item.pdf_url else 1)

    existing_links = {
        link.paper_id: link
        for link in db.scalars(
            select(SessionPaper).where(SessionPaper.session_id == session_id)
        ).all()
    }
    linked_papers: list[Paper] = []

    for candidate in ordered:
        existing = _find_existing_paper(db, candidate)
        if existing is not None:
            _backfill_paper_metadata(existing, candidate)
            if not existing.pdf_url and candidate.pdf_url:
                existing.pdf_url = candidate.pdf_url
            paper = existing
        else:
            paper = Paper(
                title=candidate.title,
                normalized_title=normalize_title(candidate.title),
                authors=candidate.authors,
                year=candidate.year,
                abstract=candidate.abstract,
                doi=candidate.doi,
                arxiv_id=candidate.arxiv_id,
                openalex_id=candidate.openalex_id,
                source=candidate.source,
                pdf_url=candidate.pdf_url,
            )
            db.add(paper)
            db.flush()

        if paper.id not in existing_links:
            rank = len(existing_links) + 1
            link = SessionPaper(
                session_id=session_id,
                paper_id=paper.id,
                rank=rank,
                approved=False,
            )
            db.add(link)
            existing_links[paper.id] = link

        if paper not in linked_papers:
            linked_papers.append(paper)

    research_session.status = "papers_discovered"
    db.commit()
    return linked_papers, failures


def ingest_approved_papers(
    db: Session,
    session_id: int,
    settings: Settings,
    *,
    download_fn: Callable[..., Path] = download_pdf,
    extract_fn: Callable[..., list[PageText]] = extract_pages,
) -> tuple[list[Paper], list[PaperFailure]]:
    """Download PDFs and extract 1-indexed pages for approved session papers.

    Args:
        db: Open SQLAlchemy session.
        session_id: ResearchSession ID.
        settings: Application settings containing data_dir and limits.
        download_fn: PDF download callable (overrideable in tests).
        extract_fn: PyMuPDF extraction callable (overrideable in tests).

    Returns:
        Tuple of (successfully extracted Paper rows, explicit PDF failures).

    Raises:
        SearchError: If session has no approved papers or zero PDFs yield text.
    """
    stmt = (
        select(Paper)
        .join(SessionPaper, SessionPaper.paper_id == Paper.id)
        .where(
            SessionPaper.session_id == session_id,
            SessionPaper.approved.is_(True),
        )
        .order_by(SessionPaper.rank.asc())
    )
    approved_papers = db.scalars(stmt).all()
    if not approved_papers:
        raise SearchError(f"Session {session_id} has no approved papers to extract.")

    pdf_dir = settings.data_dir / "pdfs"
    extracted: list[Paper] = []
    failures: list[PaperFailure] = []

    for paper in approved_papers:
        if paper.extraction_status == "extracted" and paper.page_count > 0:
            extracted.append(paper)
            continue

        candidate = PaperCandidate(
            title=paper.title,
            authors=paper.authors,
            year=paper.year,
            abstract=paper.abstract,
            doi=paper.doi,
            arxiv_id=paper.arxiv_id,
            openalex_id=paper.openalex_id,
            pdf_url=paper.pdf_url,
            source=(
                paper.source
                if paper.source in ("arxiv", "openalex", "both")
                else "openalex"
            ),
        )
        dest_path = pdf_dir / _paper_filename(candidate)
        try:
            local_pdf = download_fn(
                paper.pdf_url,
                dest_path,
                timeout_seconds=settings.http_timeout_seconds,
                max_bytes=settings.pdf_max_bytes,
            )
            pages = extract_fn(
                local_pdf,
                min_total_chars=settings.scanned_pdf_min_chars,
            )
        except PDFError as exc:
            status_label = (
                "failed_scanned" if isinstance(exc, ScannedPDFError) else "failed_pdf"
            )
            logger.warning("Skipping approved paper '%s': %s", paper.title, exc)
            paper.extraction_status = status_label
            paper.extraction_error = str(exc)
            failures.append(
                PaperFailure(stage="pdf", target=paper.title, reason=str(exc))
            )
            continue

        paper.pages.clear()
        paper.pdf_path = str(local_pdf)
        paper.page_count = len(pages)
        paper.extraction_status = "extracted"
        paper.extraction_error = None
        for page in pages:
            paper.pages.append(
                PaperPage(
                    paper_id=paper.id,
                    page_number=page.page_number,
                    text=page.text,
                    char_count=page.char_count,
                )
            )
        extracted.append(paper)

    db.commit()
    db.expire_all()
    if not extracted:
        raise SearchError(
            "None of the approved papers yielded extractable PDF text: "
            + "; ".join(f"{item.target}: {item.reason}" for item in failures)
        )
    return extracted, failures
