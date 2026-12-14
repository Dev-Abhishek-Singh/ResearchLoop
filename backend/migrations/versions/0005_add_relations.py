"""Add relations table for cross-paper claim comparisons.

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-14 11:08:13.684133
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | Sequence[str] | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create relations table linking verified claims across papers."""
    op.create_table(
        "relations",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("claim_a_id", sa.Integer(), nullable=False),
        sa.Column("claim_b_id", sa.Integer(), nullable=False),
        sa.Column("label", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("user_verdict", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["claim_a_id"], ["claims.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["claim_b_id"], ["claims.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "session_id",
            "claim_a_id",
            "claim_b_id",
            name="uq_session_claim_pair",
        ),
    )
    op.create_index(
        op.f("ix_relations_claim_a_id"),
        "relations",
        ["claim_a_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_relations_claim_b_id"),
        "relations",
        ["claim_b_id"],
        unique=False,
    )
    op.create_index(op.f("ix_relations_label"), "relations", ["label"], unique=False)
    op.create_index(
        op.f("ix_relations_session_id"),
        "relations",
        ["session_id"],
        unique=False,
    )


def downgrade() -> None:
    """Drop relations table."""
    op.drop_index(op.f("ix_relations_session_id"), table_name="relations")
    op.drop_index(op.f("ix_relations_label"), table_name="relations")
    op.drop_index(op.f("ix_relations_claim_b_id"), table_name="relations")
    op.drop_index(op.f("ix_relations_claim_a_id"), table_name="relations")
    op.drop_table("relations")
