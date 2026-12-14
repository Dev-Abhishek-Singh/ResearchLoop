"""Local text embeddings via fastembed and pgvector similarity retrieval.

Why it exists: converts text chunks and queries into 384-d vectors without API calls.
Pipeline stage: Phase 2 indexing/retrieval (and Phase 3/4 claim similarity search).
"""

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.config import Settings
from app.db import Chunk, Paper, SessionPaper
from app.pdf import chunk_pages
from app.schemas import RetrievedChunk


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str, cache_dir_str: str) -> TextEmbedding:
    cache_dir = cache_dir_str if cache_dir_str else None
    return TextEmbedding(model_name=model_name, cache_dir=cache_dir)


def get_embedding_model(
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: Path | None = None,
) -> TextEmbedding:
    """Load and cache the local fastembed TextEmbedding model.

    Args:
        model_name: HuggingFace/fastembed model identifier.
        cache_dir: Optional local directory for downloaded ONNX weights.

    Returns:
        Initialized TextEmbedding model running locally on this machine.

    Raises:
        ValueError: If fastembed cannot locate or initialize model_name.
    """
    cache_dir_str = str(cache_dir) if cache_dir is not None else ""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    return _load_embedding_model(model_name, cache_dir_str)


def embed_passages(
    texts: Sequence[str],
    *,
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> list[list[float]]:
    """Embed document passages into normalized float vectors locally.

    Args:
        texts: Ordered sequence of passage strings to embed.
        model_name: Embedding model name used when model is not passed explicitly.
        cache_dir: Optional directory for ONNX model cache.
        model: Optional pre-loaded TextEmbedding instance (useful in tests).

    Returns:
        List of float vectors matching the input order of texts.

    Raises:
        ValueError: If model initialization fails or output count mismatches input.
    """
    if not texts:
        return []
    active_model = model or get_embedding_model(model_name, cache_dir=cache_dir)
    vectors = [vec.tolist() for vec in active_model.passage_embed(texts)]
    if len(vectors) != len(texts):
        raise ValueError(
            f"Expected {len(texts)} passage embeddings, got {len(vectors)}."
        )
    return vectors


def embed_query(
    query: str,
    *,
    model_name: str = "BAAI/bge-small-en-v1.5",
    cache_dir: Path | None = None,
    model: TextEmbedding | None = None,
) -> list[float]:
    """Embed a single retrieval query using model-specific query formatting.

    Args:
        query: Non-empty query string.
        model_name: Embedding model name used when model is not passed explicitly.
        cache_dir: Optional directory for ONNX model cache.
        model: Optional pre-loaded TextEmbedding instance.

    Returns:
        Single embedding vector as a list of floats.

    Raises:
        ValueError: If query is blank or embedding generation yields no vector.
    """
    cleaned = query.strip()
    if not cleaned:
        raise ValueError("Cannot embed an empty query.")
    active_model = model or get_embedding_model(model_name, cache_dir=cache_dir)
    vectors = [vec.tolist() for vec in active_model.query_embed(cleaned)]
    if not vectors:
        raise ValueError("Query embedding returned no vectors.")
    return vectors[0]


def index_session_chunks(
    db: Session,
    session_id: int,
    settings: Settings,
    *,
    embed_passages_fn: Callable[..., list[list[float]]] = embed_passages,
) -> int:
    """Chunk and embed all unindexed extracted papers linked to a session.

    Args:
        db: Open SQLAlchemy session.
        session_id: Research session ID whose papers should be indexed.
        settings: Application settings controlling chunk sizes and embedding model.
        embed_passages_fn: Passage embedding callable (overrideable in tests).

    Returns:
        Count of newly created Chunk rows persisted in the database.

    Raises:
        ValueError: If chunk sizes or embedding outputs are invalid.
    """
    stmt = (
        select(Paper)
        .join(SessionPaper, SessionPaper.paper_id == Paper.id)
        .options(selectinload(Paper.pages))
        .where(
            SessionPaper.session_id == session_id,
            Paper.extraction_status == "extracted",
        )
        .order_by(SessionPaper.rank.asc())
    )
    papers = db.scalars(stmt).all()
    if not papers:
        return 0

    already_indexed_ids = set(
        db.scalars(
            select(Chunk.paper_id)
            .where(Chunk.paper_id.in_([paper.id for paper in papers]))
            .distinct()
        ).all()
    )
    model_cache_dir = settings.data_dir / "cache" / "fastembed"
    created_count = 0

    for paper in papers:
        # Skip papers already indexed so repeated runs stay idempotent.
        if paper.id in already_indexed_ids or not paper.pages:
            continue

        page_chunks = chunk_pages(
            paper.pages,
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
        )
        if not page_chunks:
            continue

        vectors = embed_passages_fn(
            [chunk.text for chunk in page_chunks],
            model_name=settings.embedding_model,
            cache_dir=model_cache_dir,
        )
        for chunk, vector in zip(page_chunks, vectors, strict=True):
            db.add(
                Chunk(
                    paper_id=paper.id,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=chunk.text,
                    char_count=chunk.char_count,
                    embedding=vector,
                )
            )
            created_count += 1

    db.commit()
    return created_count


def _cosine_distance(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 1.0
    return 1.0 - (dot / (norm_a * norm_b))


def retrieve_similar_chunks(
    db: Session,
    session_id: int,
    query_embedding: list[float],
    *,
    top_k: int = 12,
) -> list[RetrievedChunk]:
    """Retrieve the top-k closest chunks for a session by cosine distance.

    Args:
        db: Open SQLAlchemy session.
        session_id: Research session ID restricting candidate papers.
        query_embedding: Query embedding vector matching Chunk.embedding dimensions.
        top_k: Maximum number of chunks to return.

    Returns:
        Ordered list of RetrievedChunk items sorted from smallest cosine distance.

    Raises:
        ValueError: If top_k <= 0 or query_embedding is empty.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")
    if not query_embedding:
        raise ValueError("query_embedding cannot be empty.")

    dialect_name = db.get_bind().dialect.name
    if dialect_name == "postgresql":
        distance_expr = Chunk.embedding.cosine_distance(query_embedding)
        stmt = (
            select(Chunk, Paper, distance_expr.label("distance"))
            .join(Paper, Paper.id == Chunk.paper_id)
            .join(SessionPaper, SessionPaper.paper_id == Paper.id)
            .where(SessionPaper.session_id == session_id)
            .order_by(distance_expr.asc())
            .limit(top_k)
        )
        rows = db.execute(stmt).all()
        return [
            RetrievedChunk(
                chunk_id=chunk.id,
                paper_id=paper.id,
                paper_title=paper.title,
                paper_year=paper.year,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                text=chunk.text,
                distance=float(distance),
            )
            for chunk, paper, distance in rows
        ]

    # SQLite fallback for unit tests without pgvector SQL operators.
    stmt = (
        select(Chunk, Paper)
        .join(Paper, Paper.id == Chunk.paper_id)
        .join(SessionPaper, SessionPaper.paper_id == Paper.id)
        .where(SessionPaper.session_id == session_id)
    )
    scored = [
        RetrievedChunk(
            chunk_id=chunk.id,
            paper_id=paper.id,
            paper_title=paper.title,
            paper_year=paper.year,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            text=chunk.text,
            distance=_cosine_distance(query_embedding, chunk.embedding),
        )
        for chunk, paper in db.execute(stmt).all()
    ]
    scored.sort(key=lambda item: item.distance)
    return scored[:top_k]
