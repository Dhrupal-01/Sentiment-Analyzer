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
    # This revision id is 39 characters, but Alembic creates alembic_version.version_num as
    # VARCHAR(32). SQLite ignores the length; Postgres rejects the id when Alembic records it
    # after this function, and rolls back the whole upgrade. Widen the column there first.
    # The downgrade leaves it wide: narrowing it could not hold this id either.
    if op.get_bind().dialect.name == "postgresql":
        op.alter_column(
            "alembic_version",
            "version_num",
            type_=sa.String(255),
            existing_type=sa.String(32),
            existing_nullable=False,
        )
    with op.batch_alter_table("ingestion_runs") as batch_op:
        batch_op.add_column(
            sa.Column("already_seen", sa.Integer(), nullable=False, server_default="0")
        )


def downgrade() -> None:
    with op.batch_alter_table("ingestion_runs") as batch_op:
        batch_op.drop_column("already_seen")
