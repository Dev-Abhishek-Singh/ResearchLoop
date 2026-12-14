"""FastAPI entrypoint, lifespan setup, and operational routes for ResearchLoop.

Why it exists: exposes HTTP endpoints and manages startup/shutdown of shared resources.
Pipeline stage: outer API boundary orchestrating health checks and future pipeline runs.
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, status
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import (
    check_database_health,
    create_db_engine,
    create_session_factory,
    get_db,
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
