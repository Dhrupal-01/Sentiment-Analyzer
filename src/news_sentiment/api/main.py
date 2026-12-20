"""FastAPI web application entrypoint for News Sentiment Analyzer."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from news_sentiment.api.dependencies import get_db
from news_sentiment.api.errors import register_error_handlers
from news_sentiment.api.rate_limit import get_rate_limiter
from news_sentiment.api.router import api_v1_router
from news_sentiment.api.schemas import HealthResponse
from news_sentiment.config.logging import configure_logging, get_logger
from news_sentiment.config.settings import Settings, get_settings
from news_sentiment.models.base import SentimentModel
from news_sentiment.models.registry import get_model, list_serving_models
from news_sentiment.storage.database import get_db_session, get_engine, run_migrations

logger = get_logger(__name__)


def preload_registered_models(
    model_names: list[str] | None = None,
) -> dict[str, SentimentModel]:
    """Preload sentiment models into memory once at application startup for CPU inference."""
    loaded: dict[str, SentimentModel] = {}
    target_names = model_names if model_names is not None else list_serving_models()
    for name in target_names:
        if name not in list_serving_models():
            logger.warning("Model '%s' is for evaluation only and is not preloaded.", name)
            continue
        try:
            model = get_model(name)
            # Warm up model prediction pipeline
            model.predict_one("System startup warmup check")
            loaded[name] = model
            logger.info("Preloaded sentiment model: '%s' (v%s)", model.name, model.version)
        except Exception as exc:
            logger.warning(
                "Model '%s' could not be initialized during startup warmup: %s",
                name,
                exc,
                extra={"model_name": name, "error": str(exc)},
            )
    return loaded


# Written to configs/topics.yaml if it is missing. Queries are terms separated by " OR "
# (see sources/query.py); a multi-word term is matched as a phrase.
DEFAULT_TOPICS: list[dict[str, Any]] = [
    {
        "name": "markets",
        "query": "stock market OR equities OR trading OR S&P 500",
        "is_active": True,
    },
    {
        "name": "economy",
        "query": "inflation OR gdp OR interest rates OR recession OR federal reserve",
        "is_active": True,
    },
    {
        "name": "technology",
        "query": "artificial intelligence OR chips OR software OR semiconductor OR tech",
        "is_active": True,
    },
    {
        "name": "crypto",
        "query": "bitcoin OR cryptocurrency OR ethereum OR blockchain OR digital assets",
        "is_active": True,
    },
]


def seed_topics_from_config(
    session: Session, config_path: Path = Path("configs/topics.yaml")
) -> None:
    """Ensure configs/topics.yaml exists and seed its topics into the database if missing."""
    import yaml

    from news_sentiment.storage.repository import TopicRepository

    default_topics = DEFAULT_TOPICS

    if not config_path.exists():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        with config_path.open("w", encoding="utf-8") as f:
            yaml.dump({"topics": default_topics}, f, default_flow_style=False)

    try:
        with config_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
            topics_data = data.get("topics", [])
    except Exception as exc:
        logger.warning("Could not read %s: %s", config_path, exc)
        return

    for item in topics_data:
        name = item.get("name", "").strip().lower()
        query = item.get("query", "").strip()
        if name and not TopicRepository.get_topic(session, name):
            TopicRepository.add_topic(session, name=name, query=query)
    session.commit()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup, database schema initialization, and model preloading.

    Uses the settings given to create_app (stored on app.state), not get_settings(), so an
    app built for testing never migrates or seeds the database the environment names.
    """
    settings: Settings = getattr(app.state, "settings", None) or get_settings()
    configure_logging(log_level=settings.log_level, log_format=settings.log_format)
    logger.info(
        "Starting %s (v%s) in %s mode",
        settings.app_name,
        settings.app_version,
        settings.environment,
        extra={"environment": settings.environment, "version": settings.app_version},
    )

    # 1. Run database migrations
    if settings.environment != "testing":
        try:
            run_migrations(settings.database_url)
            logger.info("Database migrations applied successfully")
        except Exception as exc:
            logger.error("Failed to apply database migrations: %s", exc)

    # 2. Seed topics from configs/topics.yaml
    if settings.environment != "testing":
        try:
            with get_db_session(get_engine(settings.database_url)) as session:
                seed_topics_from_config(session)
            logger.info("Database topics seeded from configs/topics.yaml")
        except Exception as exc:
            logger.warning("Could not seed topics from config: %s", exc)

    # 3. Configure rate limiter settings
    rate_limiter = get_rate_limiter()
    rate_limiter.requests_per_minute = settings.api_rate_limit_per_minute
    rate_limiter.trusted_proxies = settings.trusted_proxies
    rate_limiter.enabled = (
        settings.environment != "testing" or settings.api_rate_limit_per_minute > 0
    )

    # 4. Preload all registered models once at startup (CPU inference)
    preloaded = preload_registered_models(settings.active_models)
    app.state.models = preloaded
    logger.info("Completed startup model preloading: %s", list(preloaded.keys()))

    yield

    logger.info("Shutting down %s", settings.app_name)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    app_settings = settings or get_settings()

    application = FastAPI(
        title=app_settings.app_name,
        version=app_settings.app_version,
        description=(
            "Production-quality News Sentiment Analyzer API: collect headlines, classify "
            "sentiment with multi-model inference, explain predictions with token attributions, "
            "and track thematic sentiment trends over time."
        ),
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    application.state.settings = app_settings

    if settings is not None:
        application.dependency_overrides[get_settings] = lambda: settings
        limiter = get_rate_limiter()
        limiter.requests_per_minute = settings.api_rate_limit_per_minute

    # 1. Register consistent error handlers
    register_error_handlers(application, debug=app_settings.debug)

    # 2. Configure CORS middleware for frontend origin
    application.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 3. Mount versioned API routes under /api/v1
    application.include_router(api_v1_router)

    # 4. Root system health probe
    @application.get(
        "/health",
        response_model=HealthResponse,
        tags=["System"],
        summary="Service liveness and health probe",
        description="Check API status, database connectivity, and preloaded models.",
    )
    def root_health_check(
        request: Request,
        session: Annotated[Session, Depends(get_db)],
    ) -> HealthResponse:
        db_status = "connected"
        try:
            session.execute(text("SELECT 1"))
        except Exception:
            db_status = "error"

        models_loaded = (
            list(request.app.state.models.keys())
            if hasattr(request.app.state, "models") and isinstance(request.app.state.models, dict)
            else []
        )
        models_registered = list_serving_models()
        overall = "healthy" if db_status == "connected" else "degraded"

        return HealthResponse(
            status=overall,
            app=app_settings.app_name,
            version=app_settings.app_version,
            environment=app_settings.environment,
            database=db_status,
            models_loaded=models_loaded,
            models_registered=models_registered,
        )

    @application.get("/", tags=["System"], summary="API service index")
    def root() -> dict[str, Any]:
        """API service root information."""
        return {
            "name": app_settings.app_name,
            "version": app_settings.app_version,
            "environment": app_settings.environment,
            "docs_url": "/docs",
            "api_v1": "/api/v1",
            "health_url": "/health",
        }

    return application


app = create_app()
