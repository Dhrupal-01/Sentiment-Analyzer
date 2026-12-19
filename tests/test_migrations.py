"""Tests for Alembic schema migrations on a clean database."""

import os
import tempfile

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect


def test_migrations_clean_database_lifecycle() -> None:
    """Verify that Alembic migrations apply cleanly to a clean database, downgrade, and re-apply."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        db_url = f"sqlite:///{db_path}"
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)

        # 1. Upgrade to head
        command.upgrade(alembic_cfg, "head")

        engine = create_engine(db_url)
        inspector = inspect(engine)
        table_names = set(inspector.get_table_names())

        expected_tables = {
            "topics",
            "articles",
            "article_duplicates",
            "article_topics",
            "ingestion_runs",
            "predictions",
            "article_annotations",
            "alembic_version",
        }
        assert expected_tables.issubset(table_names)

        # Verify columns on article_annotations table
        anno_cols = {col["name"] for col in inspector.get_columns("article_annotations")}
        expected_anno_cols = {
            "id",
            "article_id",
            "annotator_id",
            "label",
            "notes",
            "created_at",
            "updated_at",
        }
        assert expected_anno_cols.issubset(anno_cols)

        # Verify columns on predictions table
        pred_cols = {col["name"] for col in inspector.get_columns("predictions")}
        expected_pred_cols = {
            "id",
            "article_id",
            "model_name",
            "model_version",
            "label",
            "score",
            "probabilities",
            "created_at",
        }
        assert expected_pred_cols.issubset(pred_cols)

        # Verify columns on articles table
        article_cols = {col["name"] for col in inspector.get_columns("articles")}
        expected_article_cols = {
            "id",
            "title",
            "normalized_title",
            "url",
            "outlet",
            "published_at",
            "fetched_at",
            "provider",
            "topic",
        }
        assert expected_article_cols.issubset(article_cols)

        # 2. Downgrade to base
        command.downgrade(alembic_cfg, "base")
        inspector_post_down = inspect(engine)
        tables_post_down = set(inspector_post_down.get_table_names())
        assert "articles" not in tables_post_down
        assert "topics" not in tables_post_down

        # 3. Re-upgrade to head
        command.upgrade(alembic_cfg, "head")
        inspector_reup = inspect(engine)
        assert "articles" in set(inspector_reup.get_table_names())
        assert "article_topics" in set(inspector_reup.get_table_names())

    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_article_topics_migration_backfill() -> None:
    """Verify that migration 0005 backfills existing articles.topic into article_topics."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        db_url = f"sqlite:///{db_path}"
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)

        # Upgrade to 0004
        command.upgrade(alembic_cfg, "0004_add_explanations_table")

        engine = create_engine(db_url)
        with engine.begin() as conn:
            conn.execute(
                sa.text(
                    "INSERT INTO articles (title, normalized_title, url, provider, "
                    "topic, fetched_at) "
                    "VALUES ('Test', 'test', 'https://example.com/t', 'rss', 'macro', "
                    "CURRENT_TIMESTAMP)"
                )
            )

        # Upgrade to 0005
        command.upgrade(alembic_cfg, "0005_add_article_topics_table")

        with engine.connect() as conn:
            rows = conn.execute(sa.text("SELECT article_id, topic FROM article_topics")).fetchall()
            assert len(rows) == 1
            assert rows[0][1] == "macro"

    finally:
        if os.path.exists(db_path):
            os.remove(db_path)


def test_model_version_column_length_migration() -> None:
    """Verify model_version column is widened to String(255) in predictions and explanations."""
    from news_sentiment.storage.models import ArticleExplanation, Prediction

    assert Prediction.model_version.type.length == 255
    assert ArticleExplanation.model_version.type.length == 255

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        db_path = tmp.name

    try:
        db_url = f"sqlite:///{db_path}"
        alembic_cfg = Config("alembic.ini")
        alembic_cfg.set_main_option("sqlalchemy.url", db_url)

        command.upgrade(alembic_cfg, "head")

        engine = create_engine(db_url)
        inspector = inspect(engine)

        pred_cols = {col["name"]: col for col in inspector.get_columns("predictions")}
        expl_cols = {col["name"]: col for col in inspector.get_columns("article_explanations")}

        assert pred_cols["model_version"]["type"].length == 255
        assert expl_cols["model_version"]["type"].length == 255
    finally:
        if os.path.exists(db_path):
            os.remove(db_path)
