"""Add article_topics table and backfill from articles.topic

Revision ID: 0005_add_article_topics_table
Revises: 0004_add_explanations_table
Create Date: 2026-10-14 12:00:00.000000

"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision: str = "0005_add_article_topics_table"
down_revision: str | None = "0004_add_explanations_table"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # 1. Create article_topics table
    op.create_table(
        "article_topics",
        sa.Column("article_id", sa.Integer(), nullable=False),
        sa.Column("topic", sa.String(length=100), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.ForeignKeyConstraint(
            ["article_id"],
            ["articles.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("article_id", "topic"),
    )
    op.create_index(
        op.f("ix_article_topics_topic"),
        "article_topics",
        ["topic"],
        unique=False,
    )

    # 2. Backfill existing articles.topic into article_topics
    op.execute(
        "INSERT INTO article_topics (article_id, topic, created_at) "
        "SELECT id, topic, CURRENT_TIMESTAMP FROM articles "
        "WHERE topic IS NOT NULL AND topic != ''"
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_article_topics_topic"), table_name="article_topics")
    op.drop_table("article_topics")
