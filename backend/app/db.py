"""Database engine, SQLAlchemy base, session dependency, and health probe.

Why it exists: provides a single PostgreSQL + pgvector connection setup for all stages.
Pipeline stage: persistence layer shared by API routes, migrations, and pipeline steps.
"""

from collections.abc import Iterator
from typing import Any

from fastapi import Request
from pgvector.psycopg import register_vector
from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Declarative base shared by all SQLAlchemy ORM table definitions."""


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine with pgvector registration for PostgreSQL.

    Args:
        database_url: SQLAlchemy connection URL (for example, postgresql+psycopg://...).

    Returns:
        Configured SQLAlchemy Engine with pre-ping enabled.

    Raises:
        sqlalchemy.exc.ArgumentError: If database_url is invalid or unknown.
    """
    engine = create_engine(database_url, pool_pre_ping=True)
    if engine.dialect.name == "postgresql":

        @event.listens_for(engine, "connect")
        def _register_pgvector(
            dbapi_connection: Any,
            _connection_record: Any,
        ) -> None:
            # Register pgvector codec on connect so VECTOR maps to Python lists.
            register_vector(dbapi_connection)

    return engine


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy session factory bound to an engine.

    Args:
        engine: SQLAlchemy Engine instance.

    Returns:
        Configured sessionmaker producing ORM Session objects.

    Raises:
        TypeError: If engine is not a valid connectable object.
    """
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db(request: Request) -> Iterator[Session]:
    """Yield a request-scoped SQLAlchemy session from application state.

    Args:
        request: Incoming FastAPI request holding app.state.session_factory.

    Yields:
        Active SQLAlchemy Session closed automatically after the request completes.

    Raises:
        RuntimeError: If the application lifespan has not initialized session_factory.
    """
    session_factory: sessionmaker[Session] | None = getattr(
        request.app.state,
        "session_factory",
        None,
    )
    if session_factory is None:
        raise RuntimeError("Database session factory is not initialized.")

    session = session_factory()
    try:
        yield session
    finally:
        session.close()


def check_database_health(session: Session) -> bool:
    """Run a lightweight SQL query to verify DB connectivity and pgvector presence.

    Args:
        session: Open SQLAlchemy Session to probe.

    Returns:
        True when the database responds and the pgvector extension is enabled.

    Raises:
        sqlalchemy.exc.SQLAlchemyError: If the database cannot be reached or queried.
    """
    session.execute(text("SELECT 1")).scalar_one()
    bind = session.get_bind()
    if bind.dialect.name != "postgresql":
        return False

    has_vector = session.execute(
        text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
    ).scalar_one()
    return bool(has_vector)
