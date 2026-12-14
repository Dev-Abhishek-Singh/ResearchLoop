"""Pydantic schemas defining API payloads and intermediate pipeline data shapes.

Why it exists: validates external search data, extracted pages, and HTTP I/O.
Pipeline stage: shared data contracts across search, PDF extraction, and FastAPI routes.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PaperCandidate(BaseModel):
    """Normalized academic paper candidate returned by search backends."""

    title: str
    authors: list[str] = Field(default_factory=list)
    year: int | None = None
    abstract: str = ""
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    pdf_url: str | None = None
    source: Literal["arxiv", "openalex", "both"]


class PageText(BaseModel):
    """Extracted plain text for a single 1-indexed PDF page."""

    page_number: int = Field(ge=1)
    text: str
    char_count: int = Field(ge=0)


class DiscoverRequest(BaseModel):
    """Request payload for discovering and extracting papers for a research question."""

    question: str = Field(min_length=3, max_length=1000)
    queries: list[str] | None = None
    target_papers: int = Field(default=15, ge=1, le=50)
    max_results_per_source: int = Field(default=40, ge=1, le=100)


class PaperFailure(BaseModel):
    """Explicit failure record when a candidate or search source fails."""

    stage: str
    target: str
    reason: str


class PaperSummary(BaseModel):
    """API summary of a stored paper without full page text."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    authors: list[str]
    year: int | None
    abstract: str
    doi: str | None
    arxiv_id: str | None
    openalex_id: str | None
    source: str
    pdf_url: str | None
    pdf_path: str | None
    page_count: int
    extraction_status: str
    extraction_error: str | None


class PaperPageOut(BaseModel):
    """API schema for a single stored page of a paper."""

    model_config = ConfigDict(from_attributes=True)

    page_number: int
    char_count: int
    text: str


class PaperDetail(PaperSummary):
    """Detailed paper representation including extracted page-level text."""

    pages: list[PaperPageOut] = Field(default_factory=list)


class DiscoverResponse(BaseModel):
    """Response payload summarizing discovery, deduplication, and PDF extraction."""

    session_id: int
    question: str
    queries: list[str]
    candidates_found: int
    deduplicated_count: int
    papers_extracted: int
    failures: list[PaperFailure] = Field(default_factory=list)
    papers: list[PaperSummary] = Field(default_factory=list)
