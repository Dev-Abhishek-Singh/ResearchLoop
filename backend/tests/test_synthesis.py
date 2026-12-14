"""Tests for Phase 4 nearest-claim pairing, relation batching, and routes."""

from collections.abc import Iterator
from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.config import Settings, get_settings
from app.db import Base, Claim, Paper, ResearchSession, get_db
from app.llm import LLMUsage
from app.main import app
from app.schemas import ClaimRelationDraft, RelationBatchDraft
from app.synthesis import (
    build_relation_batch_prompt,
    select_candidate_claim_pairs,
    synthesize_claim_relations,
)


def _unit_vec(index: int, weight: float = 1.0) -> list[float]:
    vec = [0.0] * 384
    vec[index] = weight
    vec[0] = 0.2
    return vec


def test_select_candidate_claim_pairs_excludes_same_paper_and_unverified() -> None:
    """Pairing selects top-k cross-paper verified neighbors and deduplicates pairs."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with session_factory() as db:
            session = ResearchSession(question="GNN robustness")
            db.add(session)
            db.flush()

            p1 = Paper(title="Paper One", normalized_title="paper one", source="arxiv")
            p2 = Paper(title="Paper Two", normalized_title="paper two", source="arxiv")
            p3 = Paper(
                title="Paper Three",
                normalized_title="paper three",
                source="arxiv",
            )
            db.add_all([p1, p2, p3])
            db.flush()

            # Two claims on p1 must never pair with each other.
            c1 = Claim(
                session_id=session.id,
                paper_id=p1.id,
                page_number=1,
                claim_text="Claim 1 on paper 1",
                quote="Verbatim quote one from paper 1.",
                verified=True,
                embedding=_unit_vec(1, 1.0),
            )
            c2 = Claim(
                session_id=session.id,
                paper_id=p1.id,
                page_number=2,
                claim_text="Claim 2 on paper 1",
                quote="Verbatim quote two from paper 1.",
                verified=True,
                embedding=_unit_vec(1, 0.99),
            )
            c3 = Claim(
                session_id=session.id,
                paper_id=p2.id,
                page_number=3,
                claim_text="Claim 3 on paper 2",
                quote="Verbatim quote three from paper 2.",
                verified=True,
                embedding=_unit_vec(1, 0.9),
            )
            c4 = Claim(
                session_id=session.id,
                paper_id=p3.id,
                page_number=4,
                claim_text="Claim 4 on paper 3",
                quote="Verbatim quote four from paper 3.",
                verified=True,
                embedding=_unit_vec(2, 0.8),
            )
            c_unverified = Claim(
                session_id=session.id,
                paper_id=p2.id,
                page_number=5,
                claim_text="Unverified claim must be ignored",
                quote="Unverified quote",
                verified=False,
                embedding=_unit_vec(1, 1.0),
            )
            db.add_all([c1, c2, c3, c4, c_unverified])
            db.commit()

            claims, pairs = select_candidate_claim_pairs(
                db,
                session.id,
                neighbors_k=3,
            )

            assert len(claims) == 4
            assert all(c.verified for c in claims)
            for claim_a, claim_b, _sim in pairs:
                assert claim_a.id < claim_b.id
                assert claim_a.paper_id != claim_b.paper_id
                assert claim_a.verified and claim_b.verified
    finally:
        engine.dispose()


def test_synthesize_batches_at_20_and_drops_unknown_pairs(tmp_path: Path) -> None:
    """Pairs batch in chunks of 20 and unknown LLM pair IDs are discarded."""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

    try:
        with session_factory() as db:
            session = ResearchSession(question="Scalability of GNN NIDS")
            db.add(session)
            db.flush()

            papers = [
                Paper(
                    title=f"Paper {idx}",
                    normalized_title=f"paper {idx}",
                    source="arxiv",
                )
                for idx in range(12)
            ]
            db.add_all(papers)
            db.flush()

            for idx, paper in enumerate(papers):
                db.add(
                    Claim(
                        session_id=session.id,
                        paper_id=paper.id,
                        page_number=1,
                        claim_text=f"Verified claim {idx} on GNN flow scaling.",
                        quote=f"Exact verbatim quote {idx} copied from page one.",
                        verified=True,
                        embedding=_unit_vec((idx % 5) + 1),
                    )
                )
            db.commit()

            # Check prompt delimiters on 2 pairs.
            _, sample_pairs = select_candidate_claim_pairs(
                db,
                session.id,
                neighbors_k=3,
            )
            assert len(sample_pairs) > 20
            prompt = build_relation_batch_prompt(
                session.question,
                sample_pairs[:2],
                {p.id: p.title for p in papers},
            )
            assert "<<<BEGIN_UNTRUSTED_CLAIM_PAIRS>>>" in prompt
            assert "<<<END_UNTRUSTED_CLAIM_PAIRS>>>" in prompt

            batch_sizes_seen: list[int] = []

            def _fake_llm(
                *,
                prompt: str,
                **_kwargs: object,
            ) -> tuple[RelationBatchDraft, LLMUsage]:
                import re

                found = re.findall(
                    r'claim_a_id="(\d+)" claim_b_id="(\d+)"',
                    prompt,
                )
                batch_sizes_seen.append(len(found))
                items = [
                    ClaimRelationDraft(
                        claim_a_id=int(b_id),
                        claim_b_id=int(a_id),
                        label="supports",
                        reason="Both claims report consistent GNN flow trends.",
                    )
                    for a_id, b_id in found
                ]
                # Inject a bogus ID pair to ensure code filters hallucinated pairs.
                items.append(
                    ClaimRelationDraft(
                        claim_a_id=99999,
                        claim_b_id=88888,
                        label="contradicts",
                        reason="Hallucinated pair IDs.",
                    )
                )
                return RelationBatchDraft(relations=items), LLMUsage(
                    model="gemini-3.5-flash-lite",
                    cached=False,
                    prompt_tokens=300,
                    output_tokens=120,
                    total_tokens=420,
                    latency_seconds=0.25,
                )

            settings = Settings(_env_file=None, data_dir=tmp_path)
            result = synthesize_claim_relations(
                db,
                session.id,
                settings,
                neighbors_k=3,
                batch_size=20,
                llm_fn=_fake_llm,
            )

            assert batch_sizes_seen == [20, len(sample_pairs) - 20]
            assert result.batches_sent == 2
            assert result.relations_created == len(sample_pairs)
            assert len(result.relations) == len(sample_pairs)
    finally:
        engine.dispose()


def test_relation_routes_list_contradictions_and_support_verdicts(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    """Routes return contradictions with both sources and support PATCH edits."""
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

    with session_factory() as seed_db:
        session = ResearchSession(question="Are GNN NIDS robust to perturbations?")
        seed_db.add(session)
        seed_db.flush()

        p1 = Paper(title="Robust GNN", normalized_title="robust gnn", source="arxiv")
        p2 = Paper(title="Attack GNN", normalized_title="attack gnn", source="openalex")
        seed_db.add_all([p1, p2])
        seed_db.flush()

        c1 = Claim(
            session_id=session.id,
            paper_id=p1.id,
            page_number=4,
            claim_text="E-GraphSAGE retains high F1 under random packet drops.",
            quote="E-GraphSAGE retains 96% F1 under random packet drops.",
            verified=True,
            embedding=_unit_vec(1, 1.0),
        )
        c2 = Claim(
            session_id=session.id,
            paper_id=p2.id,
            page_number=7,
            claim_text="Structural edge additions drop GNN NIDS accuracy below 55%.",
            quote="Targeted edge additions degrade GNN NIDS accuracy below 55%.",
            verified=True,
            embedding=_unit_vec(1, 0.95),
        )
        seed_db.add_all([c1, c2])
        seed_db.commit()
        session_id = session.id
        c1_id = c1.id
        c2_id = c2.id

    def _fake_llm(**_kwargs: object) -> tuple[RelationBatchDraft, LLMUsage]:
        return RelationBatchDraft(
            relations=[
                ClaimRelationDraft(
                    claim_a_id=c1_id,
                    claim_b_id=c2_id,
                    label="contradicts",
                    reason=(
                        "Paper 1 reports robustness to random drops while Paper 2 "
                        "shows severe accuracy collapse under targeted edge attacks."
                    ),
                )
            ]
        ), LLMUsage(
            model="gemini-3.5-flash-lite",
            cached=False,
            prompt_tokens=180,
            output_tokens=60,
            total_tokens=240,
            latency_seconds=0.2,
        )

    import app.main as main_module

    def _patched_relate(
        db: Session,
        sid: int,
        settings: Settings,
        *,
        neighbors_k: int | None = None,
        batch_size: int | None = None,
        include_unverified: bool = False,
    ) -> object:
        return synthesize_claim_relations(
            db,
            sid,
            settings,
            neighbors_k=neighbors_k,
            batch_size=batch_size,
            include_unverified=include_unverified,
            llm_fn=_fake_llm,
        )

    monkeypatch.setattr(main_module, "synthesize_claim_relations", _patched_relate)
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = _override_settings

    try:
        with TestClient(app) as client:
            resp = client.post(f"/sessions/{session_id}/relations")
            assert resp.status_code == 200
            data = resp.json()
            assert data["relations_created"] == 1
            assert data["label_counts"] == {"contradicts": 1}
            assert len(data["contradictions"]) == 1
            contra = data["contradictions"][0]
            assert contra["claim_a"]["paper_title"] == "Robust GNN"
            assert contra["claim_a"]["page_number"] == 4
            assert contra["claim_b"]["paper_title"] == "Attack GNN"
            assert contra["claim_b"]["page_number"] == 7

            # Repeat POST is idempotent.
            repeat_resp = client.post(f"/sessions/{session_id}/relations")
            assert repeat_resp.status_code == 200
            assert repeat_resp.json()["batches_sent"] == 0

            # Filter GET by contradicts.
            filtered = client.get(
                f"/sessions/{session_id}/relations",
                params={"label": "contradicts"},
            )
            assert filtered.status_code == 200
            assert len(filtered.json()) == 1

            # Edit label/reason -> user_verdict='edited'.
            rel_id = contra["id"]
            edit_resp = client.patch(
                f"/relations/{rel_id}",
                json={
                    "label": "qualifies",
                    "reason": "Targeted structural attacks differ from random drops.",
                },
            )
            assert edit_resp.status_code == 200
            assert edit_resp.json()["label"] == "qualifies"
            assert edit_resp.json()["user_verdict"] == "edited"

            # Reject relation -> hidden from default GET unless include_rejected=true.
            reject_resp = client.patch(
                f"/relations/{rel_id}",
                json={"user_verdict": "rejected"},
            )
            assert reject_resp.status_code == 200
            assert len(client.get(f"/sessions/{session_id}/relations").json()) == 0
            assert (
                len(
                    client.get(
                        f"/sessions/{session_id}/relations",
                        params={"include_rejected": "true"},
                    ).json()
                )
                == 1
            )
    finally:
        app.dependency_overrides.clear()
        engine.dispose()
