"""Shared pytest fixtures for FindIt Detective unit, integration, and security tests."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image


def make_test_settings(tmp_path: Path, **overrides: object) -> Settings:
    """Create isolated test settings using in-memory repo and tmp local storage."""
    params: dict[str, object] = {
        "environment": "test",
        "gemini_api_key": None,
        "repository_backend": "memory",
        "storage_backend": "local",
        "local_storage_dir": str(tmp_path / "uploads"),
        "rate_limit_writes_per_minute": 100,
        "rate_limit_verify_per_minute": 20,
    }
    params.update(overrides)
    return Settings(**params)  # type: ignore[arg-type]


@pytest.fixture()
def test_app(tmp_path: Path) -> FastAPI:
    """Return a clean FastAPI app instance per test."""
    settings = make_test_settings(tmp_path)
    return create_app(settings)


@pytest.fixture()
def client(test_app: FastAPI) -> Iterator[TestClient]:
    """Return an HTTPX/Starlette TestClient bound to an isolated app."""
    with TestClient(test_app) as test_client:
        yield test_client


def make_png_bytes(color: tuple[int, int, int] = (20, 40, 80)) -> bytes:
    """Generate a valid in-memory PNG image."""
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_jpeg_with_gps_exif() -> bytes:
    """Generate a JPEG image containing EXIF GPS metadata (tag 0x8825) for stripping tests."""
    img = Image.new("RGB", (64, 64), color=(120, 30, 30))
    exif = Image.Exif()
    # 0x010F Make, 0x8825 GPSInfo IFD pointer / sub-IFD simulation
    exif[0x010F] = "SecretPhoneMaker"
    exif[0x0110] = "PrivateGPSDevice"
    exif[0x8825] = {1: "N", 2: (37.0, 46.0, 45.0), 3: "W", 4: (122.0, 25.0, 9.0)}
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()
