"""Add is_approximation and approximation_of to article_explanations

Revision ID: 0008_explanation_approximation
Revises: 0007_add_already_seen_to_ingestion_runs
Create Date: 2026-12-19 00:00:00.000000

Rows cached before this revision did not record whether they came from a fallback, so
their true label is unknown. They are deleted instead of being guessed; they are
recomputed on the next request.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0008_explanation_approximation"
down_revision: str | None = "0007_add_already_seen_to_ingestion_runs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("DELETE FROM article_explanations")
    with op.batch_alter_table("article_explanations") as batch_op:
        batch_op.add_column(
            sa.Column("is_approximation", sa.Boolean(), nullable=False, server_default=sa.false())
        )
        batch_op.add_column(sa.Column("approximation_of", sa.String(50), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("article_explanations") as batch_op:
        batch_op.drop_column("approximation_of")
        batch_op.drop_column("is_approximation")
