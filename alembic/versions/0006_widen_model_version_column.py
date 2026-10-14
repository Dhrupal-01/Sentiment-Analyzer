"""Widen model_version to String(255) in predictions and article_explanations

Revision ID: 0006_widen_model_version_column
Revises: 0005_add_article_topics_table
Create Date: 2026-10-15 00:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0006_widen_model_version_column"
down_revision: str | None = "0005_add_article_topics_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    with op.batch_alter_table("predictions") as batch_op:
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=50),
            type_=sa.String(length=255),
            existing_nullable=False,
        )

    with op.batch_alter_table("article_explanations") as batch_op:
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=50),
            type_=sa.String(length=255),
            existing_nullable=False,
        )


def downgrade() -> None:
    with op.batch_alter_table("article_explanations") as batch_op:
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=255),
            type_=sa.String(length=50),
            existing_nullable=False,
        )

    with op.batch_alter_table("predictions") as batch_op:
        batch_op.alter_column(
            "model_version",
            existing_type=sa.String(length=255),
            type_=sa.String(length=50),
            existing_nullable=False,
        )
