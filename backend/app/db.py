"""Database engine, SQLAlchemy models, session dependency, and health probe.

Why it exists: defines relational tables and provides PostgreSQL + pgvector access.
Pipeline stage: persistence layer shared by API routes, migrations, and pipeline steps.
"""

from collections.abc import Iterator
from datetime import datetime
from typing import Any

from fastapi import Request
from pgvector.psycopg import register_vector
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

JSON_VARIANT = JSON().with_variant(JSONB(), "postgresql")
EMBEDDING_VARIANT = VECTOR(384).with_variant(JSON(), "sqlite")


class Base(DeclarativeBase):
    """Declarative base shared by all SQLAlchemy ORM table definitions."""


class ResearchSession(Base):
    """A single research-question workflow run."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    question: Mapped[str] = mapped_column(Text)
    plan: Mapped[dict[str, Any] | None] = mapped_column(JSON_VARIANT, nullable=True)
    gap_matrix: Mapped[dict[str, Any] | None] = mapped_column(
        JSON_VARIANT,
        nullable=True,
    )
    status: Mapped[str] = mapped_column(String(32), default="created")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    session_links: Mapped[list["SessionPaper"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
    )
    reports: Mapped[list["Report"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Report.id",
    )
    claims: Mapped[list["Claim"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Claim.id",
    )
    relations: Mapped[list["ClaimRelation"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ClaimRelation.id",
    )
    gaps: Mapped[list["Gap"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="Gap.id",
    )
    experiments: Mapped[list["ExperimentPlan"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ExperimentPlan.id",
    )


class Paper(Base):
    """Deduplicated academic paper metadata and local PDF extraction state."""

    __tablename__ = "papers"

    id: Mapped[int] = mapped_column(primary_key=True)
    title: Mapped[str] = mapped_column(Text)
    normalized_title: Mapped[str] = mapped_column(String(512), index=True)
    authors: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    abstract: Mapped[str] = mapped_column(Text, default="")
    doi: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    arxiv_id: Mapped[str | None] = mapped_column(String(64), unique=True, nullable=True)
    openalex_id: Mapped[str | None] = mapped_column(
        String(128),
        unique=True,
        nullable=True,
    )
    source: Mapped[str] = mapped_column(String(32))
    pdf_url: Mapped[str | None] = mapped_column(Text, nullable=True)
    pdf_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    extraction_status: Mapped[str] = mapped_column(String(32), default="pending")
    extraction_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    pages: Mapped[list["PaperPage"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        order_by="PaperPage.page_number",
    )
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        order_by="Chunk.chunk_index",
    )
    claims: Mapped[list["Claim"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
        order_by="Claim.id",
    )
    session_links: Mapped[list["SessionPaper"]] = relationship(
        back_populates="paper",
        cascade="all, delete-orphan",
    )


class SessionPaper(Base):
    """Join table tracking which papers were discovered and approved for a session."""

    __tablename__ = "session_papers"
    __table_args__ = (
        UniqueConstraint("session_id", "paper_id", name="uq_session_paper"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        index=True,
    )
    rank: Mapped[int] = mapped_column(Integer, default=0)
    approved: Mapped[bool] = mapped_column(Boolean, default=False)

    session: Mapped["ResearchSession"] = relationship(back_populates="session_links")
    paper: Mapped["Paper"] = relationship(back_populates="session_links")


class PaperPage(Base):
    """Extracted plain text for a single 1-indexed page of a paper PDF."""

    __tablename__ = "paper_pages"
    __table_args__ = (
        UniqueConstraint("paper_id", "page_number", name="uq_paper_page_number"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        index=True,
    )
    page_number: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    char_count: Mapped[int] = mapped_column(Integer)

    paper: Mapped["Paper"] = relationship(back_populates="pages")


class Chunk(Base):
    """Embedded text chunk linked to its source paper and 1-indexed page."""

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("paper_id", "chunk_index", name="uq_paper_chunk_index"),
        Index(
            "ix_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        index=True,
    )
    page_number: Mapped[int] = mapped_column(Integer)
    chunk_index: Mapped[int] = mapped_column(Integer)
    text: Mapped[str] = mapped_column(Text)
    char_count: Mapped[int] = mapped_column(Integer)
    embedding: Mapped[list[float]] = mapped_column(EMBEDDING_VARIANT)

    paper: Mapped["Paper"] = relationship(back_populates="chunks")


class Report(Base):
    """Generated Markdown report (baseline RAG or full ResearchLoop synthesis)."""

    __tablename__ = "reports"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    kind: Mapped[str] = mapped_column(String(32))
    model: Mapped[str] = mapped_column(String(128))
    content: Mapped[str] = mapped_column(Text)
    cited_paper_ids: Mapped[list[int]] = mapped_column(JSON_VARIANT, default=list)
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    session: Mapped["ResearchSession"] = relationship(back_populates="reports")


class Claim(Base):
    """Extracted scientific claim linked to a source paper, page, and quote."""

    __tablename__ = "claims"
    __table_args__ = (
        Index(
            "ix_claims_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_ops={"embedding": "vector_cosine_ops"},
            postgresql_with={"m": 16, "ef_construction": 64},
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    paper_id: Mapped[int] = mapped_column(
        ForeignKey("papers.id", ondelete="CASCADE"),
        index=True,
    )
    page_number: Mapped[int] = mapped_column(Integer)
    claim_text: Mapped[str] = mapped_column(Text)
    claim_type: Mapped[str] = mapped_column(String(32), default="finding")
    quote: Mapped[str] = mapped_column(Text)
    verified: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    verification_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(
        EMBEDDING_VARIANT,
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    session: Mapped["ResearchSession"] = relationship(back_populates="claims")
    paper: Mapped["Paper"] = relationship(back_populates="claims")


class ClaimRelation(Base):
    """Cross-paper evidence relation connecting two verified claims."""

    __tablename__ = "relations"
    __table_args__ = (
        UniqueConstraint(
            "session_id",
            "claim_a_id",
            "claim_b_id",
            name="uq_session_claim_pair",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    claim_a_id: Mapped[int] = mapped_column(
        ForeignKey("claims.id", ondelete="CASCADE"),
        index=True,
    )
    claim_b_id: Mapped[int] = mapped_column(
        ForeignKey("claims.id", ondelete="CASCADE"),
        index=True,
    )
    label: Mapped[str] = mapped_column(String(32), index=True)
    reason: Mapped[str] = mapped_column(Text)
    similarity: Mapped[float] = mapped_column(Float, default=0.0)
    user_verdict: Mapped[str] = mapped_column(String(32), default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    session: Mapped["ResearchSession"] = relationship(back_populates="relations")
    claim_a: Mapped["Claim"] = relationship(foreign_keys=[claim_a_id])
    claim_b: Mapped["Claim"] = relationship(foreign_keys=[claim_b_id])


class Gap(Base):
    """Candidate research gap derived from method x dataset matrix and verified."""

    __tablename__ = "gaps"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    title: Mapped[str] = mapped_column(String(255))
    description: Mapped[str] = mapped_column(Text)
    method_name: Mapped[str] = mapped_column(String(128))
    dataset_name: Mapped[str] = mapped_column(String(128))
    why_proposed: Mapped[str] = mapped_column(Text)
    supporting_claim_ids: Mapped[list[int]] = mapped_column(JSON_VARIANT, default=list)
    supporting_relation_ids: Mapped[list[int]] = mapped_column(
        JSON_VARIANT,
        default=list,
    )
    queries_used: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    counter_search_query: Mapped[str] = mapped_column(Text)
    counter_search_result: Mapped[dict[str, Any]] = mapped_column(
        JSON_VARIANT,
        default=dict,
    )
    status: Mapped[str] = mapped_column(String(32), default="candidate", index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    session: Mapped["ResearchSession"] = relationship(back_populates="gaps")
    experiments: Mapped[list["ExperimentPlan"]] = relationship(
        back_populates="gap",
        cascade="all, delete-orphan",
        order_by="ExperimentPlan.id",
    )


class ExperimentPlan(Base):
    """Structured experimental validation plan targeting a chosen research gap."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[int] = mapped_column(
        ForeignKey("sessions.id", ondelete="CASCADE"),
        index=True,
    )
    gap_id: Mapped[int] = mapped_column(
        ForeignKey("gaps.id", ondelete="CASCADE"),
        index=True,
    )
    hypothesis: Mapped[str] = mapped_column(Text)
    baseline: Mapped[str] = mapped_column(Text)
    independent_variables: Mapped[list[str]] = mapped_column(
        JSON_VARIANT,
        default=list,
    )
    dependent_variables: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    control_variables: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    dataset: Mapped[str] = mapped_column(Text)
    metrics: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    procedure: Mapped[list[str]] = mapped_column(JSON_VARIANT, default=list)
    expected_outcome: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="draft", index=True)
    model: Mapped[str] = mapped_column(String(128))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    session: Mapped["ResearchSession"] = relationship(back_populates="experiments")
    gap: Mapped["Gap"] = relationship(back_populates="experiments")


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
