"""FastAPI route dependencies: database sessions, rate limiting and API-key checks."""

import hmac
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Header, Request
from sqlalchemy.orm import Session

from news_sentiment.api.errors import UnauthorizedError
from news_sentiment.api.rate_limit import SimpleRateLimiter, get_rate_limiter
from news_sentiment.config.settings import Settings, get_settings
from news_sentiment.storage.database import get_db_session


def get_db() -> Iterator[Session]:
    """Provide a scoped SQLAlchemy database session for API endpoints."""
    with get_db_session() as session:
        yield session


def rate_limit_check(
    request: Request,
    limiter: Annotated[SimpleRateLimiter, Depends(get_rate_limiter)],
) -> None:
    """Evaluate sliding-window rate limit on incoming request."""
    limiter.check(request)


def require_api_key(
    x_api_key: Annotated[str | None, Header(alias="X-API-Key")] = None,
    authorization: Annotated[str | None, Header(alias="Authorization")] = None,
    settings: Annotated[Settings, Depends(get_settings)] = None,  # type: ignore[assignment]
) -> None:
    """Require CRON_API_KEY as X-API-Key or a Bearer token on protected endpoints.

    Used by the scheduled /jobs endpoints and by POST /topics, which changes what is
    collected. In the testing environment unauthenticated calls are allowed, but a wrong
    key is still rejected when one is configured.
    """
    provided_token: str | None = None
    if x_api_key:
        provided_token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        provided_token = authorization[7:].strip()

    # In testing environment, allow unauthenticated access unless a key is configured and provided
    if settings.environment == "testing":
        if (
            settings.cron_api_key
            and provided_token
            and not hmac.compare_digest(provided_token, settings.cron_api_key)
        ):
            raise UnauthorizedError("Invalid API key for this protected endpoint.")
        return

    # In every other environment, require CRON_API_KEY
    if not settings.cron_api_key:
        raise UnauthorizedError(
            f"CRON_API_KEY must be configured in '{settings.environment}' "
            "environment to call protected endpoints."
        )

    if not provided_token:
        raise UnauthorizedError("Missing X-API-Key or Bearer token for this protected endpoint.")

    if not hmac.compare_digest(provided_token, settings.cron_api_key):
        raise UnauthorizedError("Invalid X-API-Key or Bearer token for this protected endpoint.")
