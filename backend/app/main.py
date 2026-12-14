"""FastAPI entrypoint, lifespan setup, and operational routes for ResearchLoop.

Why it exists: exposes HTTP endpoints and manages startup/shutdown of shared resources.
Pipeline stage: outer API boundary orchestrating health checks and pipeline runs.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from app.analysis import (
    AnalysisCorpusEmptyError,
    AnalysisSessionNotFoundError,
    extract_and_verify_claims,
)
from app.baseline import (
    BaselineCorpusEmptyError,
    BaselineSessionNotFoundError,
    run_baseline_rag,
)
from app.config import Settings, get_settings
from app.db import (
    Claim,
    Paper,
    Report,
    ResearchSession,
    SessionPaper,
    check_database_health,
    create_db_engine,
    create_session_factory,
    get_db,
)
from app.experiment import (
    ExperimentGapNotFoundError,
    ExperimentNotFoundError,
    ExperimentSessionNotFoundError,
    list_session_experiments,
    plan_experiment_for_gap,
    update_experiment_plan,
)
from app.gaps import (
    GapNoClaimsError,
    GapNotFoundError,
    GapSessionNotFoundError,
    find_candidate_gaps,
    list_session_gaps,
    update_gap,
)
from app.llm import LLMConfigurationError, LLMError, LLMRateLimitError
from app.schemas import (
    BaselineRequest,
    BaselineResponse,
    ClaimSummary,
    DiscoverRequest,
    DiscoverResponse,
    ExperimentPlanDetail,
    ExperimentRequest,
    ExperimentUpdateRequest,
    ExtractClaimsRequest,
    ExtractClaimsResponse,
    FindGapsRequest,
    GapAnalysisResponse,
    GapDetail,
    GapUpdateRequest,
    PaperDetail,
    PaperSummary,
    RelateClaimsRequest,
    RelateClaimsResponse,
    RelationDetail,
    RelationLabel,
    RelationUpdateRequest,
    ReportSummary,
)
from app.search import (
    SearchError,
    SearchRateLimitError,
    discover_and_extract_papers,
)
from app.synthesis import (
    RelationNotFoundError,
    SynthesisNoClaimsError,
    SynthesisSessionNotFoundError,
    list_session_relations,
    synthesize_claim_relations,
    update_relation_verdict,
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Initialize database connectivity on startup and dispose pools on shutdown.

    Args:
        fastapi_app: FastAPI application instance receiving state attributes.

    Yields:
        Control back to FastAPI while the application is serving requests.

    Raises:
        sqlalchemy.exc.ArgumentError: If the configured database URL is invalid.
    """
    settings = get_settings()
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper(), logging.INFO)
    )
    engine = create_db_engine(settings.database_url)
    fastapi_app.state.engine = engine
    fastapi_app.state.session_factory = create_session_factory(engine)
    try:
        yield
    finally:
        engine.dispose()


app = FastAPI(
    title="ResearchLoop",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check(session: Annotated[Session, Depends(get_db)]) -> JSONResponse:
    """Verify API readiness, PostgreSQL connectivity, and pgvector extension status.

    Args:
        session: Request-scoped database session injected by FastAPI.

    Returns:
        JSONResponse with status 200 when healthy, or 503 if database/pgvector fails.

    Raises:
        None: SQLAlchemy errors are caught explicitly and mapped to HTTP 503.
    """
    try:
        pgvector_ready = check_database_health(session)
    except SQLAlchemyError as exc:
        logger.exception("Database health check failed")
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "database": "error",
                "pgvector": False,
                "detail": str(exc),
            },
        )

    if not pgvector_ready:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={
                "status": "degraded",
                "database": "ok",
                "pgvector": False,
                "detail": "pgvector extension is not installed",
            },
        )

    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ok",
            "database": "ok",
            "pgvector": True,
        },
    )


@app.post("/sessions/discover", response_model=DiscoverResponse)
def discover_papers(
    payload: DiscoverRequest,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> DiscoverResponse:
    """Discover papers for a research question, download PDFs, and extract pages.

    Args:
        payload: Discovery request containing research question and paper target count.
        session: Request-scoped database session.
        settings: Validated application settings.

    Returns:
        DiscoverResponse listing extracted papers and any source or PDF failures.

    Raises:
        HTTPException: 429 if search APIs rate-limit, 502 if all search APIs fail.
    """
    try:
        return discover_and_extract_papers(session, payload, settings)
    except SearchRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except SearchError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{session_id}/papers", response_model=list[PaperSummary])
def list_session_papers(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
) -> list[PaperSummary]:
    """List papers discovered for a specific research session ordered by rank.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.

    Returns:
        Ordered list of PaperSummary objects linked to the session.

    Raises:
        HTTPException: 404 if the session ID does not exist.
    """
    research_session = session.get(ResearchSession, session_id)
    if research_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found.",
        )

    stmt = (
        select(Paper)
        .join(SessionPaper, SessionPaper.paper_id == Paper.id)
        .where(SessionPaper.session_id == session_id)
        .order_by(SessionPaper.rank.asc())
    )
    papers = session.scalars(stmt).all()
    return [PaperSummary.model_validate(paper) for paper in papers]


@app.get("/papers/{paper_id}", response_model=PaperDetail)
def get_paper_detail(
    paper_id: int,
    session: Annotated[Session, Depends(get_db)],
) -> PaperDetail:
    """Fetch a stored paper with all 1-indexed extracted page texts.

    Args:
        paper_id: Database ID of the paper.
        session: Request-scoped database session.

    Returns:
        PaperDetail containing metadata and extracted pages.

    Raises:
        HTTPException: 404 if the paper ID does not exist.
    """
    stmt = select(Paper).options(selectinload(Paper.pages)).where(Paper.id == paper_id)
    paper = session.scalars(stmt).first()
    if paper is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Paper {paper_id} not found.",
        )
    return PaperDetail.model_validate(paper)


@app.post("/sessions/{session_id}/baseline", response_model=BaselineResponse)
def generate_baseline_report(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: BaselineRequest | None = None,
) -> BaselineResponse:
    """Chunk, embed locally, retrieve top-k passages, and draft a baseline RAG report.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.
        payload: Optional retrieval count overrides.

    Returns:
        BaselineResponse containing the Markdown report and retrieval/token stats.

    Raises:
        HTTPException: 404/400 on bad input, or 429/502/503 on LLM failure.
    """
    top_k = payload.top_k if payload is not None else settings.rag_top_k
    try:
        return run_baseline_rag(session, session_id, settings, top_k=top_k)
    except BaselineSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except BaselineCorpusEmptyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{session_id}/reports", response_model=list[ReportSummary])
def list_session_reports(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
) -> list[ReportSummary]:
    """List saved reports for a research session.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.

    Returns:
        List of ReportSummary objects ordered newest last.

    Raises:
        HTTPException: 404 if the session ID does not exist.
    """
    research_session = session.get(ResearchSession, session_id)
    if research_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found.",
        )

    stmt = (
        select(Report).where(Report.session_id == session_id).order_by(Report.id.asc())
    )
    reports = session.scalars(stmt).all()
    return [ReportSummary.model_validate(report) for report in reports]


@app.post("/sessions/{session_id}/claims", response_model=ExtractClaimsResponse)
def extract_session_claims(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: ExtractClaimsRequest | None = None,
) -> ExtractClaimsResponse:
    """Extract structured claims per paper and verify verbatim page quotes.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.
        payload: Optional claim cap and paper ID filter.

    Returns:
        ExtractClaimsResponse with verified survivors and dropped claims count.

    Raises:
        HTTPException: 404/400 on bad input, or 429/502/503 on LLM failure.
    """
    max_claims = payload.max_claims_per_paper if payload is not None else 8
    paper_ids = payload.paper_ids if payload is not None else None
    try:
        return extract_and_verify_claims(
            session,
            session_id,
            settings,
            max_claims_per_paper=max_claims,
            paper_ids=paper_ids,
        )
    except AnalysisSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except AnalysisCorpusEmptyError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{session_id}/claims", response_model=list[ClaimSummary])
def list_session_claims(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    verified_only: bool = True,
) -> list[ClaimSummary]:
    """List extracted claims for a session (verified-only by default).

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        verified_only: When True (default), exclude unverified dropped claims.

    Returns:
        List of ClaimSummary objects showing paper, page, quote, and status.

    Raises:
        HTTPException: 404 if the session ID does not exist.
    """
    research_session = session.get(ResearchSession, session_id)
    if research_session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Session {session_id} not found.",
        )

    stmt = (
        select(Claim, Paper.title)
        .join(Paper, Paper.id == Claim.paper_id)
        .where(Claim.session_id == session_id)
        .order_by(Claim.id.asc())
    )
    if verified_only:
        stmt = stmt.where(Claim.verified.is_(True))

    rows = session.execute(stmt).all()
    return [
        ClaimSummary(
            id=claim.id,
            session_id=claim.session_id,
            paper_id=claim.paper_id,
            paper_title=title,
            page_number=claim.page_number,
            claim_text=claim.claim_text,
            claim_type=claim.claim_type,
            quote=claim.quote,
            verified=claim.verified,
            verification_reason=claim.verification_reason,
        )
        for claim, title in rows
    ]


@app.post("/sessions/{session_id}/relations", response_model=RelateClaimsResponse)
def relate_session_claims(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: RelateClaimsRequest | None = None,
) -> RelateClaimsResponse:
    """Compare verified claims across papers and classify evidence relations.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.
        payload: Optional neighbor count and batch size overrides.

    Returns:
        RelateClaimsResponse including label counts and contradictions.

    Raises:
        HTTPException: 404/400 on bad input, or 429/502/503 on LLM failure.
    """
    neighbors_k = (
        payload.neighbors_k if payload is not None else settings.relation_neighbors_k
    )
    batch_size = (
        payload.batch_size if payload is not None else settings.relation_batch_size
    )
    include_unverified = payload.include_unverified if payload is not None else False
    try:
        return synthesize_claim_relations(
            session,
            session_id,
            settings,
            neighbors_k=neighbors_k,
            batch_size=batch_size,
            include_unverified=include_unverified,
        )
    except SynthesisSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except SynthesisNoClaimsError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{session_id}/relations", response_model=list[RelationDetail])
def get_session_relations(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    label: RelationLabel | None = None,
    include_rejected: bool = False,
) -> list[RelationDetail]:
    """List cross-paper evidence relations for a session with both source claims.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        label: Optional relation label filter (for example, 'contradicts').
        include_rejected: Whether to include user-rejected relations.

    Returns:
        List of RelationDetail objects with source papers and quotes.

    Raises:
        HTTPException: 404 if the session ID does not exist.
    """
    try:
        return list_session_relations(
            session,
            session_id,
            label=label,
            include_rejected=include_rejected,
        )
    except SynthesisSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.patch("/relations/{relation_id}", response_model=RelationDetail)
def patch_relation(
    relation_id: int,
    payload: RelationUpdateRequest,
    session: Annotated[Session, Depends(get_db)],
) -> RelationDetail:
    """Accept, reject, or edit an evidence relation's label or reasoning.

    Args:
        relation_id: Database ID of the ClaimRelation row.
        payload: Fields to update.
        session: Request-scoped database session.

    Returns:
        Updated RelationDetail object.

    Raises:
        HTTPException: 404 if relation_id does not exist.
    """
    try:
        return update_relation_verdict(session, relation_id, payload)
    except RelationNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.post("/sessions/{session_id}/gaps", response_model=GapAnalysisResponse)
def discover_session_gaps(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: FindGapsRequest | None = None,
) -> GapAnalysisResponse:
    """Build a method x dataset matrix, propose candidate gaps, and counter-search.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.
        payload: Optional flags (include_unverified defaults to False).

    Returns:
        GapAnalysisResponse with corpus size, matrix, queries used, and gaps.

    Raises:
        HTTPException: 404/400 on bad input, or 429/502/503 on LLM failure.
    """
    include_unverified = payload.include_unverified if payload is not None else False
    try:
        return find_candidate_gaps(
            session,
            session_id,
            settings,
            include_unverified=include_unverified,
        )
    except GapSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except GapNoClaimsError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get("/sessions/{session_id}/gaps", response_model=GapAnalysisResponse)
def get_session_gaps(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> GapAnalysisResponse:
    """Return stored method x dataset matrix and candidate gaps for a session.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.

    Returns:
        GapAnalysisResponse with stored matrix and candidate gaps.

    Raises:
        HTTPException: 404 if session_id does not exist.
    """
    try:
        return list_session_gaps(session, session_id, settings)
    except GapSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.patch("/gaps/{gap_id}", response_model=GapDetail)
def patch_gap(
    gap_id: int,
    payload: GapUpdateRequest,
    session: Annotated[Session, Depends(get_db)],
) -> GapDetail:
    """Approve, reject, or edit a candidate research gap.

    Args:
        gap_id: Database ID of the Gap row.
        payload: Fields to update.
        session: Request-scoped database session.

    Returns:
        Updated GapDetail.

    Raises:
        HTTPException: 404 if gap_id does not exist.
    """
    try:
        return update_gap(session, gap_id, payload)
    except GapNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.post(
    "/sessions/{session_id}/experiment",
    response_model=ExperimentPlanDetail,
)
def generate_experiment_plan(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
    settings: Annotated[Settings, Depends(get_settings)],
    payload: ExperimentRequest | None = None,
) -> ExperimentPlanDetail:
    """Generate a structured validation experiment plan for a chosen gap.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.
        settings: Validated application settings.
        payload: Optional gap_id selection.

    Returns:
        ExperimentPlanDetail saved in PostgreSQL.

    Raises:
        HTTPException: 404 on missing session/gap, or 429/502/503 on LLM error.
    """
    gap_id = payload.gap_id if payload is not None else None
    try:
        return plan_experiment_for_gap(session, session_id, settings, gap_id=gap_id)
    except (ExperimentSessionNotFoundError, ExperimentGapNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except LLMRateLimitError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except LLMError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc


@app.get(
    "/sessions/{session_id}/experiments",
    response_model=list[ExperimentPlanDetail],
)
def get_session_experiments(
    session_id: int,
    session: Annotated[Session, Depends(get_db)],
) -> list[ExperimentPlanDetail]:
    """List saved experiment plans for a research session.

    Args:
        session_id: Database ID of the research session.
        session: Request-scoped database session.

    Returns:
        List of ExperimentPlanDetail items.

    Raises:
        HTTPException: 404 if session_id does not exist.
    """
    try:
        return list_session_experiments(session, session_id)
    except ExperimentSessionNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@app.patch("/experiments/{experiment_id}", response_model=ExperimentPlanDetail)
def patch_experiment(
    experiment_id: int,
    payload: ExperimentUpdateRequest,
    session: Annotated[Session, Depends(get_db)],
) -> ExperimentPlanDetail:
    """Accept, reject, or edit an experiment plan.

    Args:
        experiment_id: Database ID of the ExperimentPlan row.
        payload: Partial fields to update.
        session: Request-scoped database session.

    Returns:
        Updated ExperimentPlanDetail.

    Raises:
        HTTPException: 404 if experiment_id does not exist.
    """
    try:
        return update_experiment_plan(session, experiment_id, payload)
    except ExperimentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
