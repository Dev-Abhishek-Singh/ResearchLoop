"""Add gaps, experiments, and sessions.gap_matrix for Phase 5.

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-14 11:14:43.222310
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0006"
down_revision: str | Sequence[str] | None = "0005"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create gaps and experiments tables plus sessions.gap_matrix."""
    json_type = sa.JSON().with_variant(
        postgresql.JSONB(astext_type=sa.Text()),
        "postgresql",
    )
    op.create_table(
        "gaps",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(length=255), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("method_name", sa.String(length=128), nullable=False),
        sa.Column("dataset_name", sa.String(length=128), nullable=False),
        sa.Column("why_proposed", sa.Text(), nullable=False),
        sa.Column("supporting_claim_ids", json_type, nullable=False),
        sa.Column("supporting_relation_ids", json_type, nullable=False),
        sa.Column("queries_used", json_type, nullable=False),
        sa.Column("counter_search_query", sa.Text(), nullable=False),
        sa.Column("counter_search_result", json_type, nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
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
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(op.f("ix_gaps_session_id"), "gaps", ["session_id"], unique=False)
    op.create_index(op.f("ix_gaps_status"), "gaps", ["status"], unique=False)
    op.create_table(
        "experiments",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("session_id", sa.Integer(), nullable=False),
        sa.Column("gap_id", sa.Integer(), nullable=False),
        sa.Column("hypothesis", sa.Text(), nullable=False),
        sa.Column("baseline", sa.Text(), nullable=False),
        sa.Column("independent_variables", json_type, nullable=False),
        sa.Column("dependent_variables", json_type, nullable=False),
        sa.Column("control_variables", json_type, nullable=False),
        sa.Column("dataset", sa.Text(), nullable=False),
        sa.Column("metrics", json_type, nullable=False),
        sa.Column("procedure", json_type, nullable=False),
        sa.Column("expected_outcome", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("model", sa.String(length=128), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("latency_seconds", sa.Float(), nullable=False),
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
        sa.ForeignKeyConstraint(["gap_id"], ["gaps.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["session_id"], ["sessions.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_experiments_gap_id"),
        "experiments",
        ["gap_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_experiments_session_id"),
        "experiments",
        ["session_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_experiments_status"),
        "experiments",
        ["status"],
        unique=False,
    )
    op.add_column("sessions", sa.Column("gap_matrix", json_type, nullable=True))


def downgrade() -> None:
    """Drop gaps, experiments, and sessions.gap_matrix."""
    op.drop_column("sessions", "gap_matrix")
    op.drop_index(op.f("ix_experiments_status"), table_name="experiments")
    op.drop_index(op.f("ix_experiments_session_id"), table_name="experiments")
    op.drop_index(op.f("ix_experiments_gap_id"), table_name="experiments")
    op.drop_table("experiments")
    op.drop_index(op.f("ix_gaps_status"), table_name="gaps")
    op.drop_index(op.f("ix_gaps_session_id"), table_name="gaps")
    op.drop_table("gaps")
