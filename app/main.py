"""FastAPI application factory, security headers, CORS, and lifecycle wiring."""

from __future__ import annotations

import logging
from pathlib import Path

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.config import Settings, get_settings
from app.dependencies import AppServices
from app.routers import api, web
from app.services.security import configure_safe_logging

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach strict HTTP security headers to every response."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        response = await call_next(request)
        # Allow Swagger UI CDN scripts/styles only on /docs and /redoc; strict 'self' elsewhere
        if request.url.path in ("/docs", "/redoc", "/openapi.json"):
            csp = (
                "default-src 'self'; "
                "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
                "img-src 'self' data: https://fastapi.tiangolo.com; "
                "object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
            )
        else:
            csp = (
                "default-src 'self'; "
                "script-src 'self'; "
                "style-src 'self'; "
                "img-src 'self' data: blob:; "
                "font-src 'self'; "
                "connect-src 'self'; "
                "object-src 'none'; "
                "base-uri 'self'; "
                "frame-ancestors 'none'"
            )
        response.headers["Content-Security-Policy"] = csp
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(self)"
        return response


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construct and configure the FindIt Detective FastAPI application."""
    cfg = settings or get_settings()
    configure_safe_logging(cfg.log_level)

    application = FastAPI(
        title=cfg.app_name,
        description=(
            "AI-powered Lost & Found platform featuring Intake, Matcher, Verifier, and "
            "Notifier agents orchestrated via an audited state machine."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    services = AppServices.build(cfg)
    application.state.services = services

    application.add_middleware(SecurityHeadersMiddleware)
    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    if STATIC_DIR.exists():
        application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    application.include_router(api.router)
    application.include_router(web.router)

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error("Unhandled error on %s: %s", request.url.path, type(exc).__name__)
        return JSONResponse(
            status_code=500,
            content={"detail": "An unexpected internal error occurred."},
        )

    return application


app = create_app()
