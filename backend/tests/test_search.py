"""Tests for arXiv search, OpenAlex search, deduplication, and discovery routes."""

import json
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db import Base, PaperPage, get_db
from app.main import app
from app.pdf import ScannedPDFError
from app.schemas import PageText, PaperCandidate
from app.search import (
    SearchError,
    SearchRateLimitError,
    build_arxiv_query,
    deduplicate_candidates,
    rebuild_abstract,
    search_arxiv,
    search_openalex,
)

SAMPLE_ARXIV_ATOM = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2103.16329v8</id>
    <published>2022-04-25T12:00:00Z</published>
    <title>E-GraphSAGE: A Graph Neural Network based Intrusion Detection System</title>
    <summary>We propose E-GraphSAGE for IoT network intrusion detection.</summary>
    <author><name>Wai Weng Lo</name></author>
    <author><name>Siamak Layeghy</name></author>
    <arxiv:doi>10.1109/NOMS54207.2022.9789878</arxiv:doi>
    <link title="pdf" href="http://arxiv.org/pdf/2103.16329v8"
          rel="related" type="application/pdf"/>
  </entry>
</feed>
"""


def test_rebuild_abstract_reconstructs_word_positions() -> None:
    """rebuild_abstract sorts OpenAlex inverted word-position index into text."""
    inverted = {
        "intrusion": [2],
        "Graph": [0],
        "detection": [3, 6],
        "neural": [1],
        "improves": [4],
        "IoT": [5],
    }
    assert (
        rebuild_abstract(inverted)
        == "Graph neural intrusion detection improves IoT detection"
    )
    assert rebuild_abstract(None) == ""


def test_build_arxiv_query_formats_natural_questions() -> None:
    """build_arxiv_query drops question stopwords and prefixes content terms."""
    query = build_arxiv_query("What are the limits of graph neural networks?")
    assert query == "all:limits AND all:graph AND all:neural AND all:networks"
    assert build_arxiv_query("ti:intrusion AND all:gnn") == "ti:intrusion AND all:gnn"


def test_search_arxiv_parses_atom_throttles_and_caches(tmp_path: Path) -> None:
    """search_arxiv parses Atom entries, enforces 3s interval, and uses disk cache."""
    calls = 0
    sleep_durations: list[float] = []
    clock_now = 10.0

    def _clock() -> float:
        return clock_now

    def _sleep(seconds: float) -> None:
        nonlocal clock_now
        sleep_durations.append(seconds)
        clock_now += seconds

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, text=SAMPLE_ARXIV_ATOM)

    cache_dir = tmp_path / "cache"
    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        first = search_arxiv(
            "graph intrusion detection",
            client=client,
            cache_dir=cache_dir,
            min_interval_seconds=3.0,
            clock_fn=_clock,
            sleep_fn=_sleep,
        )
        # Second identical query should hit disk cache without touching HTTP.
        second = search_arxiv(
            "graph intrusion detection",
            client=client,
            cache_dir=cache_dir,
            min_interval_seconds=3.0,
            clock_fn=_clock,
            sleep_fn=_sleep,
        )

    assert calls == 1
    assert len(first) == 1
    assert first == second
    assert first[0].arxiv_id == "2103.16329"
    assert first[0].doi == "10.1109/noms54207.2022.9789878"
    assert first[0].year == 2022
    assert first[0].pdf_url == "https://arxiv.org/pdf/2103.16329v8"


def test_search_arxiv_raises_on_persistent_429() -> None:
    """search_arxiv raises SearchRateLimitError instead of returning empty results."""
    transport = httpx.MockTransport(
        lambda _req: httpx.Response(429, text="Rate exceeded.")
    )
    with httpx.Client(transport=transport) as client:
        with pytest.raises(SearchRateLimitError):
            search_arxiv(
                "unique rate limited query",
                client=client,
                min_interval_seconds=0.0,
                max_retries=1,
                sleep_fn=lambda _s: None,
            )


def test_search_openalex_caches_and_extracts_locations(tmp_path: Path) -> None:
    """search_openalex rebuilds abstracts, reads location PDFs, and caches safely."""
    calls = 0
    captured_params: dict[str, str] = {}

    sample_payload = {
        "results": [
            {
                "id": "https://openalex.org/W3208773001",
                "doi": "https://doi.org/10.1109/NOMS54207.2022.9789878",
                "display_name": (
                    "E-GraphSAGE: A Graph Neural Network based "
                    "Intrusion Detection System"
                ),
                "publication_year": 2022,
                "authorships": [{"author": {"display_name": "Wai Weng Lo"}}],
                "abstract_inverted_index": {"IoT": [0], "detection": [1]},
                "best_oa_location": {
                    "pdf_url": None,
                    "landing_page_url": "https://doi.org/10.1109/x",
                },
                "locations": [
                    {
                        "pdf_url": "https://arxiv.org/pdf/2103.16329",
                        "landing_page_url": "https://arxiv.org/abs/2103.16329",
                    }
                ],
                "ids": {"arxiv": "https://arxiv.org/abs/2103.16329"},
            }
        ]
    }

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        captured_params.update(dict(request.url.params))
        return httpx.Response(200, json=sample_payload)

    cache_dir = tmp_path / "cache"
    transport = httpx.MockTransport(_handler)
    with httpx.Client(transport=transport) as client:
        first = search_openalex(
            "IoT intrusion detection",
            api_key="secret-test-key",
            client=client,
            cache_dir=cache_dir,
            min_interval_seconds=0.0,
        )
        second = search_openalex(
            "IoT intrusion detection",
            api_key="secret-test-key",
            client=client,
            cache_dir=cache_dir,
            min_interval_seconds=0.0,
        )

    assert calls == 1
    assert captured_params["api_key"] == "secret-test-key"
    assert first == second
    assert first[0].openalex_id == "W3208773001"
    assert first[0].arxiv_id == "2103.16329"
    assert first[0].abstract == "IoT detection"
    assert first[0].pdf_url == "https://arxiv.org/pdf/2103.16329"

    cache_files = list((cache_dir / "openalex").glob("*.json"))
    assert len(cache_files) == 1
    assert "secret-test-key" not in cache_files[0].read_text(encoding="utf-8")


def test_search_openalex_raises_on_invalid_json() -> None:
    """search_openalex raises SearchError explicitly on malformed JSON."""
    transport = httpx.MockTransport(lambda _req: httpx.Response(200, text="{not-json"))
    with httpx.Client(transport=transport) as client:
        with pytest.raises(SearchError):
            search_openalex(
                "malformed json test",
                client=client,
                min_interval_seconds=0.0,
            )


def test_deduplicate_candidates_merges_across_sources() -> None:
    """deduplicate_candidates merges DOI, arXiv ID, and title+year duplicates."""
    c1 = PaperCandidate(
        title="E-GraphSAGE for IoT",
        authors=["Wai Weng Lo"],
        year=2022,
        abstract="Short",
        arxiv_id="2103.16329",
        pdf_url="https://arxiv.org/pdf/2103.16329.pdf",
        source="arxiv",
    )
    c2 = PaperCandidate(
        title="E-GraphSAGE for IoT!",
        authors=["Wai Weng Lo", "Siamak Layeghy"],
        year=2022,
        abstract="Much longer OpenAlex abstract text.",
        doi="10.1109/noms.2022",
        openalex_id="W3208773001",
        source="openalex",
    )
    c3 = PaperCandidate(
        title="Another Paper on Intrusion Detection",
        year=2024,
        openalex_id="W999",
        pdf_url="https://example.org/p2.pdf",
        source="openalex",
    )

    merged = deduplicate_candidates([c1, c2, c3])

    assert len(merged) == 2
    assert merged[0].source == "both"
    assert merged[0].arxiv_id == "2103.16329"
    assert merged[0].openalex_id == "W3208773001"
    assert merged[0].doi == "10.1109/noms.2022"
    assert merged[0].abstract == "Much longer OpenAlex abstract text."
    assert merged[0].pdf_url == "https://arxiv.org/pdf/2103.16329.pdf"


def test_discover_and_detail_endpoints_store_papers_and_pages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /sessions/discover deduplicates, skips scanned PDFs, and stores pages."""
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

    def _fake_arxiv(query: str, **_kwargs: object) -> list[PaperCandidate]:
        return [
            PaperCandidate(
                title="Scanned Paper",
                year=2023,
                arxiv_id="2301.00001",
                pdf_url="https://example.org/scanned.pdf",
                source="arxiv",
            ),
            PaperCandidate(
                title="Valid Paper One",
                authors=["Alice Researcher"],
                year=2024,
                arxiv_id="2401.00002",
                pdf_url="https://example.org/valid1.pdf",
                source="arxiv",
            ),
        ]

    def _fake_openalex(query: str, **_kwargs: object) -> list[PaperCandidate]:
        return [
            PaperCandidate(
                title="Valid Paper One",
                authors=["Alice Researcher"],
                year=2024,
                doi="10.1000/valid1",
                openalex_id="W1",
                pdf_url="https://example.org/valid1.pdf",
                source="openalex",
            ),
            PaperCandidate(
                title="Valid Paper Two",
                authors=["Bob Scientist"],
                year=2025,
                doi="10.1000/valid2",
                openalex_id="W2",
                pdf_url="https://example.org/valid2.pdf",
                source="openalex",
            ),
        ]

    def _fake_download(pdf_url: str | None, dest_path: Path, **_kwargs: object) -> Path:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        dest_path.write_bytes(b"%PDF-1.4 synthetic")
        return dest_path

    def _fake_extract(pdf_path: Path, **_kwargs: object) -> list[PageText]:
        if "2301.00001" in pdf_path.name:
            raise ScannedPDFError("PDF has no text layer.")
        return [
            PageText(page_number=1, text=f"Page 1 of {pdf_path.name}", char_count=24),
            PageText(page_number=2, text=f"Page 2 of {pdf_path.name}", char_count=24),
        ]

    # Patch the default function parameters on discover_and_extract_papers via main.
    import app.main as main_module
    from app.search import discover_and_extract_papers

    def _patched_discover(db: Session, payload: object, settings: Settings) -> object:
        return discover_and_extract_papers(
            db,
            payload,
            settings,
            arxiv_search_fn=_fake_arxiv,
            openalex_search_fn=_fake_openalex,
            download_fn=_fake_download,
            extract_fn=_fake_extract,
        )

    monkeypatch.setattr(main_module, "discover_and_extract_papers", _patched_discover)
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = _override_settings

    try:
        with TestClient(app) as client:
            resp = client.post(
                "/sessions/discover",
                json={
                    "question": "graph neural networks intrusion detection",
                    "target_papers": 2,
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["candidates_found"] == 4
            assert data["deduplicated_count"] == 3
            assert data["papers_extracted"] == 2
            assert len(data["failures"]) == 1
            assert "no text layer" in data["failures"][0]["reason"]
            assert data["papers"][0]["source"] == "both"

            session_id = data["session_id"]
            list_resp = client.get(f"/sessions/{session_id}/papers")
            assert list_resp.status_code == 200
            assert len(list_resp.json()) == 2

            paper_id = data["papers"][0]["id"]
            detail_resp = client.get(f"/papers/{paper_id}")
            assert detail_resp.status_code == 200
            detail = detail_resp.json()
            assert detail["page_count"] == 2
            assert len(detail["pages"]) == 2
            assert detail["pages"][0]["page_number"] == 1

            assert json.loads(json.dumps(data))["papers_extracted"] == 2
            with session_factory() as check_db:
                assert len(check_db.scalars(select(PaperPage)).all()) == 4
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
