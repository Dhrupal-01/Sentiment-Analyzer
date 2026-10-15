import os
from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from news_sentiment.api.dependencies import get_db
from news_sentiment.api.main import create_app
from news_sentiment.config.settings import Settings
from news_sentiment.storage.database import init_db
from news_sentiment.storage.models import Base


@pytest.fixture
def test_settings() -> Settings:
    """Fixture providing dedicated test settings."""
    env_db_url = os.environ.get("TEST_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if env_db_url and env_db_url.startswith(("postgresql", "postgres")):
        db_url = env_db_url
    else:
        db_url = "sqlite:///:memory:"

    return Settings(
        environment="testing",
        debug=True,
        log_level="DEBUG",
        log_format="console",
        database_url=db_url,
        api_rate_limit_per_minute=1000,
    )


@pytest.fixture
def test_engine(test_settings: Settings) -> Generator[Engine, None, None]:
    """Fixture providing an in-memory SQLite engine with StaticPool or a PostgreSQL engine."""
    db_url = test_settings.database_url
    if db_url.startswith("sqlite"):
        engine = create_engine(
            db_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        init_db(engine)
        yield engine
        engine.dispose()
    else:
        engine = create_engine(db_url)
        init_db(engine)
        yield engine
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def client(test_settings: Settings, test_engine: Engine) -> Generator[TestClient, None, None]:
    """Fixture providing a FastAPI TestClient with database session override."""
    test_app = create_app(settings=test_settings)

    def override_get_db() -> Generator[Session, None, None]:
        with Session(test_engine) as session:
            yield session
            session.commit()

    test_app.dependency_overrides[get_db] = override_get_db
    with TestClient(test_app) as test_client:
        yield test_client
    test_app.dependency_overrides.clear()
