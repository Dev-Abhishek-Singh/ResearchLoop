"""Tests for PDF downloading and PyMuPDF page-level extraction."""

from pathlib import Path

import httpx
import pymupdf
import pytest

from app.pdf import (
    NoPDFError,
    PDFExtractionError,
    PDFRateLimitError,
    ScannedPDFError,
    download_pdf,
    extract_pages,
)


def _make_sample_pdf(path: Path, page_texts: list[str]) -> Path:
    doc = pymupdf.open()
    for text in page_texts:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(path)
    doc.close()
    return path


def test_extract_pages_returns_1_indexed_text(tmp_path: Path) -> None:
    """extract_pages preserves 1-based page numbers across multi-page PDFs."""
    pdf_path = _make_sample_pdf(
        tmp_path / "sample.pdf",
        [
            "Page one reports 94.2% accuracy on CICIDS2017 intrusion flows."
            " Additional verification sentence on page one.",
            "Page two discusses final evaluation on UNSW-NB15 dataset.",
        ],
    )

    pages = extract_pages(pdf_path, min_total_chars=50)

    assert len(pages) == 2
    assert pages[0].page_number == 1
    assert "94.2% accuracy" in pages[0].text
    assert pages[1].page_number == 2
    assert "final evaluation" in pages[1].text
    assert pages[1].char_count == len(pages[1].text)


def test_extract_pages_rejects_scanned_pdf(tmp_path: Path) -> None:
    """extract_pages raises ScannedPDFError when pages contain no text layer."""
    scanned_path = _make_sample_pdf(tmp_path / "scanned.pdf", ["", ""])

    with pytest.raises(ScannedPDFError):
        extract_pages(scanned_path, min_total_chars=50)


def test_extract_pages_rejects_corrupt_pdf(tmp_path: Path) -> None:
    """extract_pages raises PDFExtractionError on invalid binary payloads."""
    bad_path = tmp_path / "corrupt.pdf"
    bad_path.write_bytes(b"not really a pdf file")

    with pytest.raises(PDFExtractionError):
        extract_pages(bad_path)


def test_download_pdf_validates_pdf_header_and_writes_atomically(
    tmp_path: Path,
) -> None:
    """download_pdf writes valid PDF bytes and rejects HTML/404/429 responses."""
    pdf_path = _make_sample_pdf(
        tmp_path / "source.pdf",
        ["This is a genuine synthetic PDF payload with enough text for testing."],
    )
    pdf_bytes = pdf_path.read_bytes()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/paper.pdf":
            return httpx.Response(
                200,
                headers={"content-type": "application/pdf"},
                content=pdf_bytes,
            )
        if request.url.path == "/paywall":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                content=b"<html><body>Please log in</body></html>",
            )
        if request.url.path == "/ratelimit":
            return httpx.Response(429, headers={"Retry-After": "1"})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        dest = download_pdf(
            "https://example.org/paper.pdf",
            tmp_path / "downloaded.pdf",
            client=client,
        )
        assert dest.exists()
        assert dest.read_bytes() == pdf_bytes

        with pytest.raises(NoPDFError):
            download_pdf(
                "https://example.org/paywall",
                tmp_path / "paywall.pdf",
                client=client,
            )

        with pytest.raises(NoPDFError):
            download_pdf(
                "https://example.org/missing.pdf",
                tmp_path / "missing.pdf",
                client=client,
            )

        with pytest.raises(PDFRateLimitError):
            download_pdf(
                "https://example.org/ratelimit",
                tmp_path / "ratelimit.pdf",
                client=client,
                max_retries=1,
                sleep_fn=lambda _seconds: None,
            )

    with pytest.raises(NoPDFError):
        download_pdf(None, tmp_path / "none.pdf")
