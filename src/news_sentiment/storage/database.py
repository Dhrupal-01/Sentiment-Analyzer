"""Database engine, connection pooling, and session management."""

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from news_sentiment.config.settings import get_settings
from news_sentiment.storage.models import Base

_ENGINES: dict[str, Engine] = {}
_SESSIONMAKERS: dict[Engine, sessionmaker[Session]] = {}


def get_engine(database_url: str | None = None) -> Engine:
    """Create or return a cached SQLAlchemy Engine instance per process URL."""
    url = database_url or get_settings().database_url
    if url not in _ENGINES:
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _ENGINES[url] = create_engine(url, connect_args=connect_args, echo=False)
    return _ENGINES[url]


def get_session_factory(engine: Engine | None = None) -> sessionmaker[Session]:
    """Create or return a scoped sessionmaker factory bound to the engine."""
    eng = engine or get_engine()
    if eng not in _SESSIONMAKERS:
        _SESSIONMAKERS[eng] = sessionmaker(autocommit=False, autoflush=False, bind=eng)
    return _SESSIONMAKERS[eng]


@contextmanager
def get_db_session(engine: Engine | None = None) -> Generator[Session, None, None]:
    """Provide a transactional database session scope."""
    factory = get_session_factory(engine)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db(engine: Engine | None = None) -> None:
    """Initialize database schema tables directly (used for fast in-memory test fixtures)."""
    eng = engine or get_engine()
    Base.metadata.create_all(bind=eng)


def run_migrations(database_url: str | None = None) -> None:
    """Run Alembic database migrations up to head."""
    from pathlib import Path

    from alembic import command
    from alembic.config import Config

    ini_path = Path("alembic.ini")
    if not ini_path.is_file():
        ini_path = Path(__file__).resolve().parents[3] / "alembic.ini"
    alembic_cfg = Config(str(ini_path))
    url = database_url or get_settings().database_url
    alembic_cfg.set_main_option("sqlalchemy.url", url)
    command.upgrade(alembic_cfg, "head")
