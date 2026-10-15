"""Protected automation endpoints for scheduled collection and analysis jobs."""

import hmac
import time
import uuid
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, BackgroundTasks, Depends, Header, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from news_sentiment.api.dependencies import get_db
from news_sentiment.api.errors import BadRequestError, NotFoundError, UnauthorizedError
from news_sentiment.api.schemas import (
    JobAcceptedResponse,
    JobCollectAndAnalyzeRequest,
    JobCollectAndAnalyzeResponse,
    JobStatusResponse,
)
from news_sentiment.config.logging import get_logger
from news_sentiment.config.settings import Settings, get_settings
from news_sentiment.models.pipeline import InferencePipeline
from news_sentiment.models.registry import get_model
from news_sentiment.sources.service import IngestionService
from news_sentiment.storage.database import get_db_session
from news_sentiment.storage.models import Topic

logger = get_logger(__name__)

router = APIRouter(prefix="/jobs", tags=["Jobs & Automation"])

_JOB_STATUSES: dict[str, dict[str, Any]] = {}


def verify_cron_auth(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
) -> None:
    """Validate API key authorization for scheduled automated background tasks."""
    provided_token: str | None = None
    if x_api_key:
        provided_token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        provided_token = authorization[7:].strip()

    # In testing environment, allow unauthenticated access unless a key is configured and provided
    if settings.environment == "testing":
        if settings.cron_api_key and provided_token:
            if not hmac.compare_digest(provided_token, settings.cron_api_key):
                raise UnauthorizedError("Invalid API key for protected scheduled job.")
        return

    # In every other environment, require CRON_API_KEY
    if not settings.cron_api_key:
        raise UnauthorizedError(
            f"CRON_API_KEY must be configured in '{settings.environment}' environment to execute jobs."
        )

    if not provided_token:
        raise UnauthorizedError(
            "Missing X-API-Key or Bearer token for protected scheduled job."
        )

    if not hmac.compare_digest(provided_token, settings.cron_api_key):
        raise UnauthorizedError(
            "Invalid X-API-Key or Bearer token for protected scheduled job."
        )


def _run_collect_and_analyze_background(
    run_id: str,
    request: JobCollectAndAnalyzeRequest,
    engine: Any = None,
) -> None:
    """Execute scheduled batch collection and inference pipeline in background."""
    start_time = time.perf_counter()
    _JOB_STATUSES[run_id]["status"] = "running"
    _JOB_STATUSES[run_id]["started_at"] = datetime.now(UTC).isoformat()

    try:
        with get_db_session(engine=engine) as session:
            ingestion_service = IngestionService()
            pipeline = InferencePipeline()

            articles_fetched = 0
            articles_inserted = 0
            duplicates_found = 0
            topics_processed = 0

            if request.topic:
                clean_top = request.topic.strip().lower()
                topic_obj = session.scalar(
                    select(Topic).where(func.lower(Topic.name) == clean_top)
                )
                if not topic_obj:
                    raise BadRequestError(f"Topic '{request.topic}' not found.")
                summary = ingestion_service.ingest_topic(
                    topic=topic_obj.name,
                    source=request.source,
                    query=topic_obj.query,
                    limit=request.limit_per_topic,
                    session=session,
                )
                topics_processed = 1
                articles_fetched = summary.articles_fetched
                articles_inserted = summary.articles_inserted
                duplicates_found = summary.duplicates_found
            else:
                summaries = ingestion_service.collect_all(
                    source=request.source,
                    limit=request.limit_per_topic,
                    session=session,
                )
                topics_processed = len(summaries)
                articles_fetched = sum(s.articles_fetched for s in summaries)
                articles_inserted = sum(s.articles_inserted for s in summaries)
                duplicates_found = sum(s.duplicates_found for s in summaries)

            articles_scored: dict[str, int] = {}
            for model_name in request.models:
                try:
                    model = get_model(model_name)
                    inf_summary = pipeline.score_unprocessed(
                        model=model,
                        topic=request.topic,
                        batch_size=32,
                        session=session,
                    )
                    articles_scored[model_name] = inf_summary.articles_scored
                except Exception as exc:
                    logger.error("Failed to run inference for model '%s': %s", model_name, exc)
                    articles_scored[model_name] = 0

            elapsed = time.perf_counter() - start_time
            result = JobCollectAndAnalyzeResponse(
                status="completed",
                topics_processed=topics_processed,
                articles_fetched=articles_fetched,
                articles_inserted=articles_inserted,
                duplicates_found=duplicates_found,
                articles_scored=articles_scored,
                elapsed_seconds=round(elapsed, 3),
            )
            _JOB_STATUSES[run_id]["status"] = "completed"
            _JOB_STATUSES[run_id]["ended_at"] = datetime.now(UTC).isoformat()
            _JOB_STATUSES[run_id]["result"] = result
            logger.info("Job %s completed in %.2fs", run_id, elapsed)

    except Exception as exc:
        elapsed = time.perf_counter() - start_time
        _JOB_STATUSES[run_id]["status"] = "failed"
        _JOB_STATUSES[run_id]["ended_at"] = datetime.now(UTC).isoformat()
        _JOB_STATUSES[run_id]["error"] = str(exc)
        logger.exception("Job %s failed after %.2fs: %s", run_id, elapsed, exc)


@router.post(
    "/collect-and-analyze",
    response_model=JobAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Trigger scheduled collection and model analysis",
    description=(
        "Enqueue background collection of headlines and model inference on unprocessed articles."
    ),
)
def run_collect_and_analyze_job(
    request: JobCollectAndAnalyzeRequest,
    background_tasks: BackgroundTasks,
    session: Annotated[Session, Depends(get_db)],
    _auth: Annotated[None, Depends(verify_cron_auth)] = None,
) -> JobAcceptedResponse:
    """Schedule batch collection and inference pipeline as a background task."""
    run_id = uuid.uuid4().hex
    _JOB_STATUSES[run_id] = {
        "run_id": run_id,
        "status": "pending",
        "started_at": datetime.now(UTC).isoformat(),
        "ended_at": None,
        "result": None,
        "error": None,
    }
    bind_engine = session.get_bind()
    background_tasks.add_task(
        _run_collect_and_analyze_background, run_id, request, engine=bind_engine
    )
    logger.info(
        "Queued background job %s for topic=%s, source=%s",
        run_id,
        request.topic,
        request.source,
    )

    return JobAcceptedResponse(
        run_id=run_id,
        status="accepted",
        message="Collection and analysis job accepted and queued in background.",
    )


@router.get(
    "/{run_id}",
    response_model=JobStatusResponse,
    summary="Retrieve background job execution status",
    description="Check the execution state and metrics of an accepted background job.",
)
def get_job_status(
    run_id: str,
    _auth: Annotated[None, Depends(verify_cron_auth)] = None,
) -> JobStatusResponse:
    """Return status, timestamps, and result of a background job."""
    job = _JOB_STATUSES.get(run_id)
    if not job:
        raise NotFoundError(
            f"Job with run ID '{run_id}' not found.",
            details={"run_id": run_id},
        )
    return JobStatusResponse(
        run_id=job["run_id"],
        status=job["status"],
        started_at=job.get("started_at"),
        ended_at=job.get("ended_at"),
        result=job.get("result"),
        error=job.get("error"),
    )
