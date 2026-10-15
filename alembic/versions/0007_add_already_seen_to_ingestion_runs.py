"""Add already_seen to ingestion_runs table

Revision ID: 0007_add_already_seen_to_ingestion_runs
Revises: 0006_widen_model_version_column
Create Date: 2026-10-15 00:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0007_add_already_seen_to_ingestion_runs"
down_revision: str | None = "0006_widen_model_version_column"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("ingestion_runs") as batch_op:
        batch_op.add_column(
            sa.Column("already_seen", sa.Integer(), nullable=False, server_default="0")
        )


def downgrade() -> None:
    with op.batch_alter_table("ingestion_runs") as batch_op:
        batch_op.drop_column("already_seen")
