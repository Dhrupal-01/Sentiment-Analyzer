"""Tests for storage layer, repository operations, deduplication, and audit trails."""

import logging
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from news_sentiment.storage.database import get_db_session, get_engine, init_db, run_migrations
from news_sentiment.storage.models import Article, ArticleDuplicate, IngestionRun, Topic
from news_sentiment.storage.repository import (
    ArticleRepository,
    IngestionRunRepository,
    TopicRepository,
)


def test_topic_repository() -> None:
    """Verify Topic CRUD and uniqueness operations."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # Add topics
        t1 = TopicRepository.add_topic(session, name="markets", query="stocks inflation economy")
        session.commit()
        assert t1.id is not None
        assert t1.name == "markets"

        # Update existing topic query idempotently
        t1_updated = TopicRepository.add_topic(session, name="markets", query="updated query")
        session.commit()
        assert t1_updated.id == t1.id
        assert t1_updated.query == "updated query"

        # Add second topic
        TopicRepository.add_topic(session, name="tech", query="semiconductors AI software")
        session.commit()

        # List topics
        topics = TopicRepository.list_topics(session)
        assert len(topics) == 2
        assert [t.name for t in topics] == ["markets", "tech"]

        # Get single topic (case-insensitive)
        fetched = TopicRepository.get_topic(session, "tech")
        assert fetched is not None
        assert fetched.name == "tech"
        fetched_upper = TopicRepository.get_topic(session, "TECH")
        assert fetched_upper is not None
        assert fetched_upper.id == fetched.id


def test_article_repository_deduplication_exact_url() -> None:
    """Verify that re-fetching a URL that is already stored does not add an ArticleDuplicate row."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # 1. Ingest original article
        art1, is_inserted, reason = ArticleRepository.ingest_article(
            session=session,
            title="Markets Rally on Tech Surge - Reuters",
            url="https://reuters.com/markets/123?utm_source=twitter",
            provider="gdelt",
            topic="markets",
            outlet="Reuters",
            published_at=datetime.now(UTC),
        )
        session.commit()
        assert is_inserted is True
        assert reason is None
        assert art1.id is not None

        # 2. Ingest duplicate with same canonical URL (differing only in tracking param)
        art2, is_inserted2, reason2 = ArticleRepository.ingest_article(
            session=session,
            title="Markets Rally on Tech Surge - Reuters",
            url="https://reuters.com/markets/123?utm_medium=email",
            provider="gdelt",
            topic="markets",
            outlet="Reuters",
        )
        session.commit()
        assert is_inserted2 is False
        assert reason2 == "already_seen"
        assert art2.id == art1.id

        # Verify only 1 canonical article exists
        articles = session.scalars(select(Article)).all()
        assert len(list(articles)) == 1

        # Verify duplicate was NOT added to ArticleDuplicate (per Task 6)
        duplicates = session.scalars(select(ArticleDuplicate)).all()
        assert len(list(duplicates)) == 0


def test_article_repository_deduplication_normalized_title() -> None:
    """Verify that near-duplicate headline titles across URLs are audited as duplicates."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        # 1. Ingest initial syndicated article
        art1, is_ins1, _ = ArticleRepository.ingest_article(
            session=session,
            title="Oil Prices Slump Amid Rising Supply - Reuters",
            url="https://reuters.com/oil-slump",
            provider="gdelt",
            topic="commodities",
            outlet="Reuters",
        )
        session.commit()
        assert is_ins1 is True

        # 2. Ingest syndicated article from another outlet with identical core title
        art2, is_ins2, reason2 = ArticleRepository.ingest_article(
            session=session,
            title="Oil prices slump amid rising supply | Yahoo Finance",
            url="https://finance.yahoo.com/news/oil-slump-supply",
            provider="rss",
            topic="commodities",
            outlet="Yahoo Finance",
        )
        session.commit()
        assert is_ins2 is False
        assert reason2 == "normalized_title"
        assert art2.id == art1.id

        # Verify article count is still 1
        articles = session.scalars(select(Article)).all()
        assert len(list(articles)) == 1

        # Verify duplicate recorded
        dup = session.scalar(select(ArticleDuplicate))
        assert dup is not None
        assert dup.canonical_article_id == art1.id
        assert dup.reason == "normalized_title"
        assert dup.provider == "rss"


def test_ingestion_run_lifecycle() -> None:
    """Verify IngestionRun status and metric transitions."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        run = IngestionRunRepository.start_run(session, provider="gdelt", topic="markets")
        session.commit()
        run_id = run.id
        assert run.status == "in_progress"
        assert run.ended_at is None

        finished = IngestionRunRepository.finish_run(
            session=session,
            run_id=run_id,
            fetched=50,
            inserted=45,
            duplicates=3,
            already_seen=2,
            status="completed",
        )
        session.commit()
        assert finished is not None
        assert finished.status == "completed"
        assert finished.articles_fetched == 50
        assert finished.articles_inserted == 45
        assert finished.duplicates_found == 3
        assert finished.already_seen == 2
        assert finished.ended_at is not None


def test_topics_many_to_many_deduplication() -> None:
    """Verify deduplication stays global, but duplicate under new topic adds a link."""
    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        TopicRepository.add_topic(session, name="macro", query="inflation rates")
        TopicRepository.add_topic(session, name="markets", query="stocks equities")
        session.commit()

        # Ingest under macro
        art1, is_ins1, reason1 = ArticleRepository.ingest_article(
            session=session,
            title="Fed holds rates steady - Reuters",
            url="https://example.com/fed-rates",
            provider="rss",
            topic="macro",
            outlet="Reuters",
        )
        session.commit()
        assert is_ins1 is True
        assert reason1 is None

        # Ingest under markets (same headline and URL)
        art2, is_ins2, reason2 = ArticleRepository.ingest_article(
            session=session,
            title="Fed holds rates steady - Reuters",
            url="https://example.com/fed-rates",
            provider="rss",
            topic="markets",
            outlet="Reuters",
        )
        session.commit()
        assert is_ins2 is False
        assert art2.id == art1.id

        # Verify only 1 article exists globally
        articles_all = list(session.scalars(select(Article)).all())
        assert len(articles_all) == 1

        # Verify article appears under both topics via repository
        macro_articles = ArticleRepository.list_articles_by_topic(session, topic="macro")
        markets_articles = ArticleRepository.list_articles_by_topic(session, topic="markets")
        assert len(macro_articles) == 1
        assert len(markets_articles) == 1
        assert macro_articles[0].id == art1.id
        assert markets_articles[0].id == art1.id


def test_database_engine_caching_and_session_sharing() -> None:
    """Verify that get_engine caches by URL and get_db_session reuses engine/sessionmaker."""
    with get_db_session() as s1, get_db_session() as s2:
        assert s1.get_bind() is s2.get_bind()
        assert s1.get_bind() is get_engine()


def test_alembic_upgrade_head(tmp_path: Path) -> None:
    """Verify that run_migrations runs alembic upgrade head successfully to current schema."""
    db_file = tmp_path / "test_migration.db"
    db_url = f"sqlite:///{db_file}"
    run_migrations(db_url)

    eng = create_engine(db_url)
    with Session(eng) as s:
        res = s.execute(select(Topic)).all()
        assert res == []
        run = IngestionRun(
            provider="test",
            articles_fetched=0,
            articles_inserted=0,
            duplicates_found=0,
            already_seen=0,
        )
        s.add(run)
        s.commit()
        assert run.already_seen == 0


def test_seed_topics_from_config(tmp_path: Path) -> None:
    """Verify seed_topics_from_config creates configs/topics.yaml and seeds DB topics."""
    from news_sentiment.api.main import seed_topics_from_config

    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    config_file = tmp_path / "configs" / "topics.yaml"
    with Session(engine) as session:
        seed_topics_from_config(session, config_path=config_file)
        assert config_file.exists()

        topics = TopicRepository.list_topics(session)
        assert len(topics) >= 4
        topic_names = {t.name for t in topics}
        assert "markets" in topic_names
        assert "technology" in topic_names


def test_export_daily_script(tmp_path: Path) -> None:
    """Verify scripts/export_daily.py writes articles and predictions to daily CSVs."""
    import scripts.export_daily as export_daily

    from news_sentiment.storage.models import Prediction

    engine = create_engine("sqlite:///:memory:")
    init_db(engine)

    with Session(engine) as session:
        topic = Topic(name="markets", query="stocks", is_active=True)
        session.add(topic)
        session.flush()

        art = Article(
            title="Markets jump on earnings",
            normalized_title="markets jump on earnings",
            url="https://news.test/markets-jump",
            topic="markets",
            provider="rss",
            published_at=datetime(2026, 10, 15, 8, 30, tzinfo=UTC),
        )
        session.add(art)
        session.flush()

        pred = Prediction(
            article_id=art.id,
            model_name="vader",
            model_version="3.3.2",
            label="positive",
            score=0.62,
            probabilities={"positive": 0.8, "neutral": 0.2, "negative": 0.0},
        )
        session.add(pred)
        session.commit()

        out_dir = tmp_path / "daily"
        count = export_daily.export_date(session, "2026-10-15", out_dir)
        assert count == 1

        csv_file = out_dir / "2026-10-15.csv"
        assert csv_file.exists()
        content = csv_file.read_text(encoding="utf-8")
        assert "Markets jump on earnings" in content
        assert "vader" in content
        assert "0.6200" in content
        assert "positive" in content


def test_plain_postgresql_url_uses_the_installed_psycopg2_driver() -> None:
    """A plain postgresql:// URL must resolve to psycopg2, the driver the project installs.

    SQLAlchemy 2.1 maps postgresql:// to psycopg 3 instead, which is not a dependency, so
    every Postgres deployment and the Postgres CI job failed with ModuleNotFoundError.
    No connection is opened: building the engine only loads the dialect and its driver.
    """
    engine = get_engine("postgresql://user:secret@localhost:5432/news_sentiment")
    try:
        assert engine.dialect.driver == "psycopg2"
    finally:
        engine.dispose()


def test_run_migrations_keeps_existing_loggers_enabled(tmp_path: Path) -> None:
    """Migrations at API startup must not silence loggers that already exist.

    alembic/env.py configures logging with fileConfig, which by default disables every
    existing logger, so all warnings from modules imported before startup were dropped.
    """
    probe = logging.getLogger("news_sentiment.tests.migration_probe")
    assert probe.disabled is False

    run_migrations(f"sqlite:///{tmp_path / 'migrated.db'}")

    assert probe.disabled is False


def test_migration_0008_adds_approximation_columns_and_clears_old_cache(tmp_path: Path) -> None:
    """0008 adds is_approximation / approximation_of and deletes rows cached before it.

    Rows cached earlier lost their approximation label, so their true value is unknown;
    they are deleted rather than guessed.
    """
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import inspect, text

    db_url = f"sqlite:///{tmp_path / 'cache.db'}"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "0007_add_already_seen_to_ingestion_runs")

    engine = create_engine(db_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO articles (id, title, normalized_title, url, provider, topic, "
                "fetched_at) VALUES (1, 't', 't', 'https://x.test/1', 'rss', 'markets', "
                "'2026-01-01 00:00:00')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO article_explanations (article_id, model_name, model_version, "
                "method, prediction_label, prediction_score, attributions, created_at) "
                "VALUES (1, 'vader', '3.3.2', 'integrated_gradients', 'neutral', 0.0, '[]', "
                "'2026-01-01 00:00:00')"
            )
        )

    command.upgrade(cfg, "head")

    columns = {c["name"] for c in inspect(engine).get_columns("article_explanations")}
    assert {"is_approximation", "approximation_of"} <= columns
    with engine.connect() as conn:
        remaining = conn.execute(text("SELECT COUNT(*) FROM article_explanations")).scalar()
        articles = conn.execute(text("SELECT COUNT(*) FROM articles")).scalar()
    assert remaining == 0
    assert articles == 1
    engine.dispose()


def test_migration_0009_rewrites_space_separated_topic_queries_with_or(tmp_path: Path) -> None:
    """Old queries matched any single word; 0009 keeps that meaning in the OR format.

    RSS now splits queries on OR, so an old "stock market equities" would become one
    phrase and match almost nothing. Queries that already use OR are left alone.
    """
    from alembic import command
    from alembic.config import Config
    from sqlalchemy import text

    db_url = f"sqlite:///{tmp_path / 'topics.db'}"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)
    command.upgrade(cfg, "0008_explanation_approximation")

    engine = create_engine(db_url)
    with engine.begin() as conn:
        for i, (name, query) in enumerate(
            [("markets", "stock  market equities"), ("india", "Nifty OR Sensex"), ("one", "gold")]
        ):
            conn.execute(
                text(
                    "INSERT INTO topics (id, name, query, is_active, created_at) "
                    "VALUES (:id, :name, :query, 1, '2026-01-01 00:00:00')"
                ),
                {"id": i + 1, "name": name, "query": query},
            )

    command.upgrade(cfg, "head")

    with engine.connect() as conn:
        rows = dict(conn.execute(text("SELECT name, query FROM topics")).all())
    engine.dispose()
    assert rows == {
        "markets": "stock OR market OR equities",
        "india": "Nifty OR Sensex",
        "one": "gold",
    }
