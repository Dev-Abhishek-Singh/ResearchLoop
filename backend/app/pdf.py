"""PDF downloading and page-level text extraction using httpx and PyMuPDF.

Why it exists: fetches open-access paper PDFs safely and extracts 1-indexed page text.
Pipeline stage: Phase 1 ingestion feeding Phase 2 chunking and Phase 3 quote checks.
"""

import logging
import re
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Protocol

import httpx
import pymupdf

from app.schemas import PageText, TextChunk

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
USER_AGENT = "ResearchLoop/0.1 (academic-research-tool)"


class PDFError(Exception):
    """Base exception for explicit PDF acquisition and parsing failures."""


class NoPDFError(PDFError):
    """Raised when a paper has no reachable or valid PDF document."""


class PDFRateLimitError(PDFError):
    """Raised when a PDF host keeps returning HTTP 429 after retries."""


class ScannedPDFError(PDFError):
    """Raised when a PDF opens cleanly but has too little embedded text."""


class PDFExtractionError(PDFError):
    """Raised when a PDF file is unreadable, encrypted, oversized, or empty."""


def _is_pdf_header(header_bytes: bytes) -> bool:
    return PDF_MAGIC in header_bytes[:1024]


def _parse_retry_after(raw_value: str | None, default_seconds: float) -> float:
    if raw_value is None:
        return default_seconds
    try:
        parsed = float(raw_value.strip())
    except ValueError:
        return default_seconds
    return max(0.5, min(parsed, 10.0))


def download_pdf(
    pdf_url: str | None,
    dest_path: Path,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 30.0,
    max_bytes: int = 50 * 1024 * 1024,
    max_retries: int = 2,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Path:
    """Download a PDF to dest_path atomically, validating HTTP status and magic bytes.

    Args:
        pdf_url: Direct HTTP(S) URL of the PDF document.
        dest_path: Target local filesystem path for the downloaded PDF.
        client: Optional shared httpx.Client (primarily for dependency injection/tests).
        timeout_seconds: Per-request network timeout in seconds.
        max_bytes: Maximum allowed download size in bytes.
        max_retries: Number of retries for HTTP 429 or 503 responses.
        sleep_fn: Sleep function used between retries.

    Returns:
        Path to the verified local PDF file.

    Raises:
        NoPDFError: If the URL is missing, non-HTTP, returns 404/403, or serves HTML.
        PDFRateLimitError: If the host returns 429 after exhausting retries.
        PDFExtractionError: If the file exceeds max_bytes or fails network transfer.
    """
    if not pdf_url or not pdf_url.startswith(("http://", "https://")):
        raise NoPDFError("Paper has no valid HTTP(S) PDF URL.")

    if dest_path.exists() and dest_path.stat().st_size > 0:
        with dest_path.open("rb") as existing_file:
            if _is_pdf_header(existing_file.read(1024)):
                return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = dest_path.with_suffix(".part")

    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )

    try:
        return _stream_with_retries(
            active_client,
            pdf_url,
            dest_path,
            temp_path,
            max_bytes=max_bytes,
            max_retries=max_retries,
            sleep_fn=sleep_fn,
        )
    finally:
        if temp_path.exists():
            temp_path.unlink(missing_ok=True)
        if owns_client:
            active_client.close()


def _stream_with_retries(
    client: httpx.Client,
    pdf_url: str,
    dest_path: Path,
    temp_path: Path,
    *,
    max_bytes: int,
    max_retries: int,
    sleep_fn: Callable[[float], None],
) -> Path:
    for attempt in range(max_retries + 1):
        try:
            with client.stream("GET", pdf_url) as response:
                if response.status_code in (429, 503):
                    if attempt < max_retries:
                        wait_s = _parse_retry_after(
                            response.headers.get("Retry-After"),
                            default_seconds=2.0 * (attempt + 1),
                        )
                        sleep_fn(wait_s)
                        continue
                    if response.status_code == 429:
                        raise PDFRateLimitError(f"HTTP 429 downloading {pdf_url}")
                    raise NoPDFError(f"HTTP 503 downloading {pdf_url}")

                if response.status_code >= 400:
                    raise NoPDFError(
                        f"HTTP {response.status_code} downloading {pdf_url}"
                    )

                content_type = response.headers.get("content-type", "").lower()
                if "text/html" in content_type:
                    raise NoPDFError(
                        f"URL served HTML instead of PDF ({content_type}): {pdf_url}"
                    )

                _write_pdf_stream(response, temp_path, pdf_url, max_bytes=max_bytes)
                temp_path.replace(dest_path)
                return dest_path
        except httpx.HTTPError as exc:
            if attempt < max_retries:
                sleep_fn(1.5 * (attempt + 1))
                continue
            raise PDFExtractionError(
                f"Network error downloading {pdf_url}: {exc}"
            ) from exc

    raise PDFRateLimitError(f"Exhausted retries downloading {pdf_url}")


def _write_pdf_stream(
    response: httpx.Response,
    temp_path: Path,
    pdf_url: str,
    *,
    max_bytes: int,
) -> None:
    total_bytes = 0
    first_chunk = b""
    with temp_path.open("wb") as handle:
        for chunk in response.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            if not first_chunk:
                first_chunk = chunk[:1024]
                if not _is_pdf_header(first_chunk):
                    raise NoPDFError(
                        f"Downloaded payload does not start with %PDF-: {pdf_url}"
                    )
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise PDFExtractionError(
                    f"PDF exceeded {max_bytes} byte limit: {pdf_url}"
                )
            handle.write(chunk)

    if total_bytes == 0:
        raise NoPDFError(f"Empty response downloading {pdf_url}")


def extract_pages(
    pdf_path: Path,
    *,
    min_total_chars: int = 100,
) -> list[PageText]:
    """Extract 1-indexed page-level text from a local PDF file using PyMuPDF.

    Args:
        pdf_path: Local path to the downloaded PDF file.
        min_total_chars: Minimum non-whitespace characters required across the PDF.

    Returns:
        Ordered list of PageText objects, one per PDF page starting at page 1.

    Raises:
        NoPDFError: If pdf_path does not exist.
        ScannedPDFError: If extracted text falls below min_total_chars.
        PDFExtractionError: If the PDF is corrupt, encrypted, or contains zero pages.
    """
    if not pdf_path.exists():
        raise NoPDFError(f"PDF file not found: {pdf_path}")

    # Expand ligatures (for example, fi/fl) during extraction to ease quote matching.
    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES

    try:
        doc = pymupdf.open(pdf_path)
    except (pymupdf.FileDataError, RuntimeError, ValueError) as exc:
        raise PDFExtractionError(
            f"Failed to open PDF '{pdf_path.name}': {exc}"
        ) from exc

    try:
        if doc.needs_pass:
            raise PDFExtractionError(f"PDF '{pdf_path.name}' is password-protected.")
        if doc.page_count == 0:
            raise PDFExtractionError(f"PDF '{pdf_path.name}' has zero pages.")

        pages: list[PageText] = []
        non_whitespace_chars = 0
        for index, page in enumerate(doc):
            raw_text = page.get_text("text", flags=flags)
            # Strip NUL bytes because PostgreSQL TEXT columns reject \x00.
            clean_text = raw_text.replace("\x00", "").replace("\r\n", "\n").strip()
            non_whitespace_chars += len("".join(clean_text.split()))
            pages.append(
                PageText(
                    page_number=index + 1,
                    text=clean_text,
                    char_count=len(clean_text),
                )
            )

        if non_whitespace_chars < min_total_chars:
            raise ScannedPDFError(
                f"PDF '{pdf_path.name}' appears scanned or image-only "
                f"({non_whitespace_chars} non-whitespace chars across "
                f"{doc.page_count} pages)."
            )
        return pages
    finally:
        doc.close()


class _HasPageText(Protocol):
    page_number: int
    text: str


def chunk_text(
    text: str,
    *,
    page_number: int,
    start_chunk_index: int = 0,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[TextChunk]:
    """Split a single page's text into overlapping chunks on natural boundaries.

    Args:
        text: Extracted plain text from a single page.
        page_number: 1-indexed PDF page number owning this text.
        start_chunk_index: Starting chunk_index for sequential numbering.
        max_chars: Maximum character length per chunk.
        overlap_chars: Target character overlap carried into the next chunk.

    Returns:
        List of TextChunk items with page_number and contiguous chunk_index values.

    Raises:
        ValueError: If max_chars <= 0 or overlap_chars is outside [0, max_chars).
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars.")

    cleaned = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not cleaned:
        return []

    chunks: list[TextChunk] = []
    start = 0
    chunk_index = start_chunk_index
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + max_chars, text_len)
        if end < text_len:
            end = _find_break_offset(cleaned, start, end)

        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(
                TextChunk(
                    page_number=page_number,
                    chunk_index=chunk_index,
                    text=snippet,
                    char_count=len(snippet),
                )
            )
            chunk_index += 1

        if end >= text_len:
            break

        next_start = max(start + 1, end - overlap_chars)
        # Advance overlap start past partial words so chunks begin cleanly.
        if next_start > start:
            ws_pos = cleaned.find(" ", next_start, end)
            if ws_pos != -1 and ws_pos + 1 < end:
                next_start = ws_pos + 1
        start = next_start

    return chunks


def _find_break_offset(text: str, start: int, end: int) -> int:
    min_cut = start + max(1, (end - start) // 2)
    for sep in ("\n\n", ". ", "\n", " "):
        pos = text.rfind(sep, min_cut, end)
        if pos != -1:
            return pos + (len(sep) if sep != " " else 0)
    return end


def chunk_pages(
    pages: Sequence[_HasPageText],
    *,
    max_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[TextChunk]:
    """Chunk an ordered sequence of paper pages while keeping exact page numbers.

    Args:
        pages: Ordered page objects exposing page_number and text attributes.
        max_chars: Maximum character length per chunk.
        overlap_chars: Target character overlap between adjacent chunks on a page.

    Returns:
        Contiguously indexed list of TextChunk objects across all non-empty pages.

    Raises:
        ValueError: If max_chars or overlap_chars bounds are invalid.
    """
    all_chunks: list[TextChunk] = []
    next_index = 0
    for page in pages:
        page_chunks = chunk_text(
            page.text,
            page_number=page.page_number,
            start_chunk_index=next_index,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )
        all_chunks.extend(page_chunks)
        next_index += len(page_chunks)
    return all_chunks
