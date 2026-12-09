"""Application service container and FastAPI dependency helpers."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import HTTPException, Request, status

from app.agents.orchestrator import AgentOrchestrator
from app.config import Settings, get_settings
from app.services.email_provider import EmailProvider, create_email_provider
from app.services.gemini_client import GeminiAIClient
from app.services.repository import Repository, create_repository
from app.services.security import SlidingWindowRateLimiter
from app.services.storage import ImageStorage, create_storage


@dataclass
class AppServices:
    """Container holding singletons wired for the FastAPI application lifetime."""

    settings: Settings
    repository: Repository
    storage: ImageStorage
    ai_client: GeminiAIClient
    email_provider: EmailProvider
    orchestrator: AgentOrchestrator
    write_limiter: SlidingWindowRateLimiter
    verify_limiter: SlidingWindowRateLimiter

    @classmethod
    def build(cls, settings: Settings | None = None) -> AppServices:
        cfg = settings or get_settings()
        repo = create_repository(cfg)
        storage = create_storage(cfg)
        ai_client = GeminiAIClient(settings=cfg, repository=repo)
        email_provider = create_email_provider(cfg.email_provider)
        orchestrator = AgentOrchestrator(
            settings=cfg,
            repository=repo,
            storage=storage,
            ai_client=ai_client,
            email_provider=email_provider,
        )
        return cls(
            settings=cfg,
            repository=repo,
            storage=storage,
            ai_client=ai_client,
            email_provider=email_provider,
            orchestrator=orchestrator,
            write_limiter=SlidingWindowRateLimiter(window_seconds=60),
            verify_limiter=SlidingWindowRateLimiter(window_seconds=60),
        )


def get_services(request: Request) -> AppServices:
    """Retrieve AppServices container from FastAPI app state."""
    services: AppServices = request.app.state.services
    return services


def _client_key(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def enforce_write_rate_limit(request: Request) -> None:
    """Rate limit state-mutating endpoints."""
    services = get_services(request)
    allowed, retry_after = services.write_limiter.check_and_record(
        key=_client_key(request),
        limit=services.settings.rate_limit_writes_per_minute,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many requests. Please wait before submitting again.",
            headers={"Retry-After": str(retry_after)},
        )


def enforce_verify_rate_limit(request: Request) -> None:
    """Strict rate limit on ownership verification attempts."""
    services = get_services(request)
    allowed, retry_after = services.verify_limiter.check_and_record(
        key=f"verify:{_client_key(request)}",
        limit=services.settings.rate_limit_verify_per_minute,
    )
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Verification rate limit exceeded. Please wait before trying again.",
            headers={"Retry-After": str(retry_after)},
        )
