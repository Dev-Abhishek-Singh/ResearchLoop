"""Pydantic schemas defining API payloads and intermediate pipeline data shapes.

Why it exists: validates external search data, extracted pages, LLM outputs, and I/O.
Pipeline stage: shared data contracts across all backend modules and FastAPI routes.
"""

from datetime import datetime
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


class TextChunk(BaseModel):
    """Chunked passage sliced from a single 1-indexed PDF page."""

    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    text: str
    char_count: int = Field(ge=1)


class RetrievedChunk(BaseModel):
    """Top-k retrieved chunk returned by vector similarity search."""

    chunk_id: int
    paper_id: int
    paper_title: str
    paper_year: int | None
    page_number: int
    chunk_index: int
    text: str
    distance: float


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


class BaselineRequest(BaseModel):
    """Optional parameters when running the baseline RAG report."""

    top_k: int = Field(default=12, ge=1, le=50)


class ReportSection(BaseModel):
    """Structured report section returned by the LLM before Markdown rendering."""

    heading: str
    body: str
    cited_paper_ids: list[int] = Field(default_factory=list)


class BaselineReportDraft(BaseModel):
    """Structured LLM output for the plain RAG baseline report."""

    executive_summary: str
    sections: list[ReportSection] = Field(min_length=1)
    candidate_gaps: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ReportSummary(BaseModel):
    """API representation of a saved Markdown report."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    kind: str
    model: str
    content: str
    cited_paper_ids: list[int]
    prompt_tokens: int
    output_tokens: int
    latency_seconds: float
    created_at: datetime


class BaselineResponse(BaseModel):
    """Response returned after chunking, retrieval, and baseline synthesis."""

    session_id: int
    report_id: int
    kind: str
    model: str
    chunks_indexed: int
    chunks_retrieved: int
    retrieved_chunks: list[RetrievedChunk]
    cited_paper_ids: list[int]
    prompt_tokens: int
    output_tokens: int
    cached: bool
    latency_seconds: float
    content: str


class ExtractedClaimDraft(BaseModel):
    """Single structured claim proposed by the LLM with its supporting quote."""

    claim_text: str = Field(min_length=10)
    claim_type: Literal["finding", "method", "limitation", "dataset"] = "finding"
    page_number: int = Field(ge=1)
    quote: str = Field(min_length=10)


class PaperClaimsDraft(BaseModel):
    """List of structured claims extracted from a single paper."""

    claims: list[ExtractedClaimDraft] = Field(default_factory=list)


class ClaimSummary(BaseModel):
    """API schema for a stored claim with page, quote, and verification status."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    paper_id: int
    paper_title: str | None = None
    page_number: int
    claim_text: str
    claim_type: str
    quote: str
    verified: bool
    verification_reason: str | None


class ExtractClaimsRequest(BaseModel):
    """Optional parameters for Phase 3 claim extraction and quote verification."""

    max_claims_per_paper: int = Field(default=8, ge=1, le=20)
    paper_ids: list[int] | None = None


class ExtractClaimsResponse(BaseModel):
    """Summary of extracted claims, verified survivors, and dropped counts."""

    session_id: int
    model: str
    papers_processed: int
    total_extracted: int
    verified_count: int
    unverified_count: int
    prompt_tokens: int
    output_tokens: int
    cached_calls: int
    verified_claims: list[ClaimSummary] = Field(default_factory=list)
    rejected_claims: list[ClaimSummary] = Field(default_factory=list)


RelationLabel = Literal["supports", "contradicts", "qualifies", "insufficient"]
UserVerdict = Literal["pending", "accepted", "rejected", "edited"]


class ClaimRelationDraft(BaseModel):
    """Single cross-paper relation classification returned by the LLM."""

    claim_a_id: int
    claim_b_id: int
    label: RelationLabel
    reason: str = Field(min_length=5)


class RelationBatchDraft(BaseModel):
    """Batch response containing relation classifications for up to 20 pairs."""

    relations: list[ClaimRelationDraft] = Field(default_factory=list)


class RelateClaimsRequest(BaseModel):
    """Optional parameters when running Phase 4 cross-paper claim relation synthesis."""

    neighbors_k: int = Field(default=3, ge=1, le=10)
    batch_size: int = Field(default=20, ge=1, le=20)
    include_unverified: bool = False


class RelationUpdateRequest(BaseModel):
    """Payload to accept, reject, or edit a stored evidence relation."""

    user_verdict: UserVerdict | None = None
    label: RelationLabel | None = None
    reason: str | None = Field(default=None, min_length=5)


class RelationDetail(BaseModel):
    """Evidence relation returned with full claim, quote, and paper metadata."""

    id: int
    session_id: int
    label: str
    reason: str
    similarity: float
    user_verdict: str
    claim_a: ClaimSummary
    claim_b: ClaimSummary


class RelateClaimsResponse(BaseModel):
    """Summary of cross-paper claim pairing, classification, and contradictions."""

    session_id: int
    model: str
    verified_claims_count: int
    candidate_pairs_count: int
    batches_sent: int
    relations_created: int
    label_counts: dict[str, int]
    prompt_tokens: int
    output_tokens: int
    cached_calls: int
    contradictions: list[RelationDetail] = Field(default_factory=list)
    relations: list[RelationDetail] = Field(default_factory=list)


GapStatus = Literal[
    "candidate",
    "weakened_by_counter_search",
    "approved",
    "rejected",
]
ExperimentStatus = Literal["draft", "approved", "rejected", "edited"]


class MatrixCellDraft(BaseModel):
    """Observed method x dataset cell returned by the LLM from session claims."""

    method_name: str
    dataset_name: str
    paper_ids: list[int] = Field(default_factory=list)
    claim_ids: list[int] = Field(default_factory=list)
    summary: str


class CandidateGapDraft(BaseModel):
    """Single candidate gap proposed by the LLM from empty cells or tensions."""

    title: str = Field(min_length=5)
    method_name: str = Field(min_length=2)
    dataset_name: str = Field(min_length=2)
    description: str = Field(min_length=15)
    why_proposed: str = Field(min_length=15)
    supporting_claim_ids: list[int] = Field(default_factory=list)
    supporting_relation_ids: list[int] = Field(default_factory=list)
    counter_search_query: str = Field(min_length=5)


class GapAnalysisDraft(BaseModel):
    """Structured LLM output for the method x dataset matrix and candidate gaps."""

    methods: list[str] = Field(min_length=2, max_length=10)
    datasets: list[str] = Field(min_length=2, max_length=10)
    observed_cells: list[MatrixCellDraft] = Field(default_factory=list)
    candidate_gaps: list[CandidateGapDraft] = Field(min_length=1, max_length=8)


class MatrixCellOut(BaseModel):
    """Validated matrix cell linking method and dataset to verified DB records."""

    method_name: str
    dataset_name: str
    covered: bool
    paper_ids: list[int] = Field(default_factory=list)
    claim_ids: list[int] = Field(default_factory=list)
    summary: str = ""


class GapMatrixOut(BaseModel):
    """Complete method x dataset coverage matrix for a session corpus."""

    corpus_size: int
    methods: list[str]
    datasets: list[str]
    cells: list[MatrixCellOut]


class CounterSearchHit(BaseModel):
    """Single literature hit returned during gap counter-search."""

    title: str
    year: int | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None
    pdf_url: str | None = None
    source: str
    matches_method_and_dataset: bool = False


class CounterSearchResult(BaseModel):
    """Structured record of the counter-search attempt for one candidate gap."""

    query: str
    hits_count: int
    matched_hits_count: int
    source_errors: list[str] = Field(default_factory=list)
    top_hits: list[CounterSearchHit] = Field(default_factory=list)


class GapDetail(BaseModel):
    """API schema for a candidate gap with provenance and counter-search."""

    id: int
    session_id: int
    title: str
    description: str
    method_name: str
    dataset_name: str
    why_proposed: str
    supporting_claim_ids: list[int]
    supporting_relation_ids: list[int]
    queries_used: list[str]
    counter_search_query: str
    counter_search_result: CounterSearchResult
    status: str


class GapUpdateRequest(BaseModel):
    """Payload for approving, rejecting, or editing a candidate gap."""

    status: GapStatus | None = None
    title: str | None = Field(default=None, min_length=5)
    description: str | None = Field(default=None, min_length=15)


class FindGapsRequest(BaseModel):
    """Optional parameters for Phase 5 gap matrix and counter-search."""

    include_unverified: bool = False


class GapAnalysisResponse(BaseModel):
    """Complete Phase 5 gap matrix and counter-searched candidate gaps."""

    session_id: int
    model: str
    corpus_size: int
    queries_used: list[str]
    matrix: GapMatrixOut
    gaps: list[GapDetail]
    prompt_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False


class ExperimentPlanDraft(BaseModel):
    """Structured LLM output defining a concrete validation experiment."""

    hypothesis: str = Field(min_length=15)
    baseline: str = Field(min_length=5)
    independent_variables: list[str] = Field(min_length=1)
    dependent_variables: list[str] = Field(min_length=1)
    control_variables: list[str] = Field(default_factory=list)
    dataset: str = Field(min_length=3)
    metrics: list[str] = Field(min_length=1)
    procedure: list[str] = Field(min_length=2)
    expected_outcome: str = Field(min_length=10)


class ExperimentRequest(BaseModel):
    """Request payload for planning an experiment around a chosen gap."""

    gap_id: int | None = None


class ExperimentUpdateRequest(BaseModel):
    """Payload to accept, reject, or edit an experiment plan in the UI."""

    status: ExperimentStatus | None = None
    hypothesis: str | None = Field(default=None, min_length=10)
    baseline: str | None = Field(default=None, min_length=3)
    independent_variables: list[str] | None = None
    dependent_variables: list[str] | None = None
    control_variables: list[str] | None = None
    dataset: str | None = Field(default=None, min_length=3)
    metrics: list[str] | None = None
    procedure: list[str] | None = None
    expected_outcome: str | None = None


class ExperimentPlanDetail(BaseModel):
    """API representation of a saved experiment plan."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: int
    gap_id: int
    hypothesis: str
    baseline: str
    independent_variables: list[str]
    dependent_variables: list[str]
    control_variables: list[str]
    dataset: str
    metrics: list[str]
    procedure: list[str]
    expected_outcome: str
    status: str
    model: str
    prompt_tokens: int
    output_tokens: int
    latency_seconds: float
    cached: bool = False


class ResearchPlanDraft(BaseModel):
    """Structured search plan and scoping criteria proposed before paper search."""

    refined_question: str = Field(min_length=5)
    scope_notes: str = Field(min_length=5)
    search_queries: list[str] = Field(min_length=2, max_length=6)
    inclusion_criteria: list[str] = Field(default_factory=list)
    exclusion_criteria: list[str] = Field(default_factory=list)


class ResearchPlanOut(ResearchPlanDraft):
    """Persisted plan metadata including target corpus size."""

    target_papers: int = 15


class FullReportDraft(BaseModel):
    """Structured full synthesis report returned by Gemini Flash before rendering."""

    executive_summary: str = Field(min_length=20)
    sections: list[ReportSection] = Field(min_length=1)
    tension_analysis: str = Field(min_length=15)
    gap_rationale: str = Field(min_length=15)
    experiment_overview: str = Field(min_length=15)
    limitations: list[str] = Field(default_factory=list)


class FullReportRequest(BaseModel):
    """Optional parameters for generating the full cited report."""

    include_unverified: bool = False
    include_relations: bool = True


class FullReportResponse(BaseModel):
    """Response returned after generating the full database-cited synthesis report."""

    session_id: int
    report_id: int
    kind: str
    model: str
    corpus_size: int
    verified_claims_count: int
    unverified_claims_dropped: int
    relations_count: int
    cited_paper_ids: list[int]
    prompt_tokens: int
    output_tokens: int
    cached: bool
    latency_seconds: float
    content: str


class SessionSummary(BaseModel):
    """Summary of a research session for listing in the UI."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    status: str
    plan: dict | None = None
    created_at: datetime
    updated_at: datetime


class WorkflowStartRequest(BaseModel):
    """Payload to start a new checkpointed LangGraph ResearchLoop run."""

    question: str = Field(min_length=3, max_length=1000)
    target_papers: int = Field(default=15, ge=1, le=50)


class WorkflowResumeRequest(BaseModel):
    """Approval decision resuming an interrupted LangGraph workflow gate."""

    decision: dict


class WorkflowStatusResponse(BaseModel):
    """Live checkpointed state and pending human-approval gate payload."""

    session_id: int
    thread_id: str
    question: str
    status: str
    current_step: str
    paused: bool
    pending_gate: str | None = None
    interrupt_payload: dict | None = None
    state_values: dict = Field(default_factory=dict)
