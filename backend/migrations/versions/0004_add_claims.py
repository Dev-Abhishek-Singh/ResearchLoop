"""Add claims table with quote verification and pgvector embedding index.

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-14 11:02:04.740952
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import VECTOR

revision: str = "0004"
down_revision: str | Sequence[str] | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create claims table with HNSW vector index."""
    op.create_table(
        "claims",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("paper_id", sa.Integer(), nullable=False),
        sa.Column("page_number", sa.Integer(), nullable=False),
        sa.Column("claim_text", sa.Text(), nullable=False),
        sa.Column("claim_type", sa.String(length=32), nullable=False),
        sa.Column("quote", sa.Text(), nullable=False),
        sa.Column("verified", sa.Boolean(), nullable=False),
        sa.Column("verification_reason", sa.Text(), nullable=True),
        sa.Column(
            "embedding",
            VECTOR(dim=384).with_variant(sa.JSON(), "sqlite"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["paper_id"], ["papers.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_claims_embedding_hnsw",
        "claims",
        ["embedding"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )
    op.create_index(op.f("ix_claims_paper_id"), "claims", ["paper_id"], unique=False)
    op.create_index(
        op.f("ix_claims_session_id"),
        "claims",
        ["session_id"],
        unique=False,
    )
    op.create_index(op.f("ix_claims_verified"), "claims", ["verified"], unique=False)


def downgrade() -> None:
    """Drop claims table."""
    op.drop_index(op.f("ix_claims_verified"), table_name="claims")
    op.drop_index(op.f("ix_claims_session_id"), table_name="claims")
    op.drop_index(op.f("ix_claims_paper_id"), table_name="claims")
    op.drop_index(
        "ix_claims_embedding_hnsw",
        table_name="claims",
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_with={"m": 16, "ef_construction": 64},
    )
    op.drop_table("claims")
