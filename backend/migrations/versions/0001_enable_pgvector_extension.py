"""Enable pgvector extension in PostgreSQL.

Revision ID: 0001
Revises:
Create Date: 2026-12-14 10:33:41.187787
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Create the pgvector extension if it does not already exist."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")


def downgrade() -> None:
    """Drop the pgvector extension if present."""
    op.execute("DROP EXTENSION IF EXISTS vector")
