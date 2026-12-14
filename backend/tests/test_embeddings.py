"""Tests for page-aware chunking, local embedding wrappers, and retrieval."""

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.db import Base, Chunk, Paper, PaperPage, ResearchSession, SessionPaper
from app.embeddings import (
    embed_passages,
    embed_query,
    index_session_chunks,
    retrieve_similar_chunks,
)
from app.pdf import chunk_pages, chunk_text
from app.schemas import PageText


class FakeTextEmbedding:
    """Deterministic local fastembed stand-in producing 384-d unit vectors."""

    def passage_embed(self, texts: list[str]) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for text in texts:
            vec = np.zeros(384, dtype=np.float32)
            if "gnn" in text.lower() or "graph" in text.lower():
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            vectors.append(vec)
        return vectors

    def query_embed(self, query: str) -> list[np.ndarray]:
        vec = np.zeros(384, dtype=np.float32)
        if "gnn" in query.lower() or "graph" in query.lower():
            vec[0] = 1.0
        else:
            vec[1] = 1.0
        return [vec]


def test_chunk_text_and_chunk_pages_preserve_page_numbers_and_overlap() -> None:
    """chunk_pages keeps exact 1-based page numbers and contiguous chunk indices."""
    p1 = PageText(
        page_number=1,
        text=("First sentence on graph neural networks. " * 20).strip(),
        char_count=820,
    )
    p2 = PageText(
        page_number=2,
        text=("Second page evaluates UNSW-NB15 dataset accuracy. " * 12).strip(),
        char_count=610,
    )

    chunks = chunk_pages([p1, p2], max_chars=300, overlap_chars=60)

    assert len(chunks) >= 5
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.char_count <= 300 for chunk in chunks)
    assert any(chunk.page_number == 1 for chunk in chunks)
    assert any(chunk.page_number == 2 for chunk in chunks)

    with pytest.raises(ValueError):
        chunk_text("abc", page_number=1, max_chars=0)
    with pytest.raises(ValueError):
        chunk_text("abc", page_number=1, max_chars=100, overlap_chars=100)


def test_embed_passages_and_embed_query_dispatch_to_local_model() -> None:
    """embed_passages and embed_query return 384-d float vectors locally."""
    fake_model = FakeTextEmbedding()
    vecs = embed_passages(["graph intrusion", "plain text"], model=fake_model)
    q_vec = embed_query("graph network", model=fake_model)

    assert len(vecs) == 2
    assert len(vecs[0]) == 384
    assert vecs[0][0] == 1.0
    assert q_vec[0] == 1.0

    with pytest.raises(ValueError):
        embed_query("   ", model=fake_model)


def test_index_session_chunks_and_retrieve_similar_chunks(tmp_path: Path) -> None:
    """index_session_chunks is idempotent and retrieves closest chunks first."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    fake_model = FakeTextEmbedding()
    settings = Settings(_env_file=None, data_dir=tmp_path, chunk_max_chars=400)

    try:
        with session_factory() as db:
            session = ResearchSession(question="graph intrusion detection")
            db.add(session)
            db.flush()

            paper = Paper(
                title="GNN Intrusion Detection",
                normalized_title="gnn intrusion detection",
                authors=["Alice"],
                year=2024,
                source="openalex",
                extraction_status="extracted",
                page_count=2,
            )
            db.add(paper)
            db.flush()

            db.add(SessionPaper(session_id=session.id, paper_id=paper.id, rank=1))
            db.add(
                PaperPage(
                    paper_id=paper.id,
                    page_number=1,
                    text="Graph neural networks detect lateral movement effectively.",
                    char_count=58,
                )
            )
            db.add(
                PaperPage(
                    paper_id=paper.id,
                    page_number=2,
                    text="Legacy packet statistics use manual feature engineering.",
                    char_count=56,
                )
            )
            db.commit()

            created_first = index_session_chunks(
                db,
                session.id,
                settings,
                embed_passages_fn=lambda texts, **_kw: embed_passages(
                    texts, model=fake_model
                ),
            )
            created_second = index_session_chunks(
                db,
                session.id,
                settings,
                embed_passages_fn=lambda texts, **_kw: embed_passages(
                    texts, model=fake_model
                ),
            )

            assert created_first == 2
            assert created_second == 0
            assert len(db.scalars(select(Chunk)).all()) == 2

            q_vec = embed_query("graph neural detection", model=fake_model)
            hits = retrieve_similar_chunks(db, session.id, q_vec, top_k=2)

            assert len(hits) == 2
            assert hits[0].page_number == 1
            assert hits[0].distance < hits[1].distance
    finally:
        engine.dispose()
