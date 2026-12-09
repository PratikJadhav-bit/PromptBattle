"""Object storage abstraction with LocalDiskStorage and Google Cloud Storage backends."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from pathlib import Path

from app.config import Settings

logger = logging.getLogger(__name__)


class ImageStorage(ABC):
    """Abstract interface for storing and retrieving sanitized item images."""

    @abstractmethod
    async def save(self, filename: str, data: bytes, content_type: str) -> str:
        """Persist sanitized image bytes and return public URL path."""

    @abstractmethod
    async def read(self, filename: str) -> bytes | None:
        """Read image bytes by filename key, or None if not found."""

    @abstractmethod
    async def delete(self, filename: str) -> None:
        """Delete an image by filename key if it exists."""


class LocalDiskStorage(ImageStorage):
    """Local filesystem image storage used for development and testing."""

    def __init__(self, base_dir: str = "uploads") -> None:
        self.base_dir = Path(base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def _safe_path(self, filename: str) -> Path:
        clean_name = Path(filename).name
        target = (self.base_dir / clean_name).resolve()
        if not target.is_relative_to(self.base_dir):
            raise ValueError("Invalid storage key.")
        return target

    async def save(self, filename: str, data: bytes, content_type: str) -> str:
        path = self._safe_path(filename)
        await asyncio.to_thread(path.write_bytes, data)
        return f"/media/{path.name}"

    async def read(self, filename: str) -> bytes | None:
        path = self._safe_path(filename)
        if not await asyncio.to_thread(path.exists):
            return None
        return await asyncio.to_thread(path.read_bytes)

    async def delete(self, filename: str) -> None:
        path = self._safe_path(filename)
        if await asyncio.to_thread(path.exists):
            await asyncio.to_thread(path.unlink)


class GCSStorage(ImageStorage):
    """Google Cloud Storage backend for Cloud Run production deployments."""

    def __init__(self, bucket_name: str, project_id: str | None = None) -> None:
        from google.cloud import storage  # type: ignore[attr-defined]

        self._client = storage.Client(project=project_id)
        self._bucket = self._client.bucket(bucket_name)

    def _safe_key(self, filename: str) -> str:
        clean = Path(filename).name
        if not clean:
            raise ValueError("Empty storage key.")
        return f"items/{clean}"

    async def save(self, filename: str, data: bytes, content_type: str) -> str:
        key = self._safe_key(filename)

        def _upload() -> None:
            blob = self._bucket.blob(key)
            blob.upload_from_string(data, content_type=content_type)

        await asyncio.to_thread(_upload)
        return f"/media/{Path(filename).name}"

    async def read(self, filename: str) -> bytes | None:
        key = self._safe_key(filename)

        def _download() -> bytes | None:
            blob = self._bucket.blob(key)
            if not blob.exists():
                return None
            result: bytes = blob.download_as_bytes()
            return result

        return await asyncio.to_thread(_download)

    async def delete(self, filename: str) -> None:
        key = self._safe_key(filename)

        def _delete() -> None:
            blob = self._bucket.blob(key)
            if blob.exists():
                blob.delete()

        await asyncio.to_thread(_delete)


def create_storage(settings: Settings) -> ImageStorage:
    """Instantiate configured ImageStorage backend."""
    if settings.storage_backend == "gcs":
        if not settings.gcs_bucket_name:
            logger.warning(
                "STORAGE_BACKEND=gcs requested without GCS_BUCKET_NAME; falling back to local."
            )
            return LocalDiskStorage(settings.local_storage_dir)
        return GCSStorage(
            bucket_name=settings.gcs_bucket_name,
            project_id=settings.gcp_project_id,
        )
    return LocalDiskStorage(settings.local_storage_dir)
