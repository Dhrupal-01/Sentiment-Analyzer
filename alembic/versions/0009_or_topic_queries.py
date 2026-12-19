"""Rewrite space-separated topic queries in the OR format

Revision ID: 0009_or_topic_queries
Revises: 0008_explanation_approximation
Create Date: 2026-12-19 00:00:00.000000

Topic queries used to be keyword lists split on spaces, where any single word matched.
They are now terms separated by " OR " (see news_sentiment/sources/query.py). A stored
query without OR is rewritten word by word, so it matches exactly what it matched before.
Queries that already contain OR are left alone.
"""

import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0009_or_topic_queries"
down_revision: str | None = "0008_explanation_approximation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_OR = re.compile(r"\s+OR\s+")


def upgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(sa.text("SELECT id, query FROM topics")).all()
    for topic_id, query in rows:
        if query is None or _OR.search(query):
            continue
        rewritten = " OR ".join(query.split())
        if rewritten != query:
            bind.execute(
                sa.text("UPDATE topics SET query = :query WHERE id = :id"),
                {"query": rewritten, "id": topic_id},
            )


def downgrade() -> None:
    bind = op.get_bind()
    rows = bind.execute(sa.text("SELECT id, query FROM topics")).all()
    for topic_id, query in rows:
        if query is not None and _OR.search(query):
            bind.execute(
                sa.text("UPDATE topics SET query = :query WHERE id = :id"),
                {"query": _OR.sub(" ", query), "id": topic_id},
            )
