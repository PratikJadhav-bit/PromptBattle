"""Security, input sanitization, image EXIF-stripping, PII redaction, and rate limiting."""

from __future__ import annotations

import hashlib
import io
import logging
import re
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass

from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_IMAGE_MIME_TYPES: dict[str, str] = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}

ALLOWED_IMAGE_EXTENSIONS: dict[str, str] = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/webp": ".webp",
}

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_API_KEY_RE = re.compile(
    r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z_-]{16,}|AQ\.[0-9A-Za-z._-]{20,})\b"
)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()]{7,}\d)(?!\w)")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ImageValidationError(ValueError):
    """Raised when an uploaded image fails security or format validation."""


@dataclass(frozen=True)
class SanitizedImage:
    """Result of validating and EXIF-stripping an uploaded image."""

    filename: str
    content_type: str
    data: bytes
    sha256: str


def redact_pii(text: str) -> str:
    """Redact emails, phone numbers, and API keys before writing to logs."""
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _API_KEY_RE.sub("[REDACTED_SECRET]", redacted)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted


class PIIRedactingFilter(logging.Filter):
    """Logging filter that strips PII and secrets from log records."""

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_pii(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    redact_pii(arg) if isinstance(arg, str) else arg for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: redact_pii(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        return True


def configure_safe_logging(level: str = "INFO") -> None:
    """Configure application logging with PII redaction enabled on root handlers."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    pii_filter = PIIRedactingFilter()
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        handler.addFilter(pii_filter)


def sanitize_text(value: str, max_length: int = 2000) -> str:
    """Strip control characters and normalize whitespace safely."""
    cleaned = _CONTROL_CHARS_RE.sub("", value)
    cleaned = " ".join(cleaned.split())
    return cleaned[:max_length]


def sanitize_for_prompt(value: str, max_length: int = 500) -> str:
    """Sanitize untrusted user text before placing inside delimited LLM prompts."""
    cleaned = sanitize_text(value, max_length=max_length)
    # Neutralize XML-like delimiter breakouts inside user content
    cleaned = cleaned.replace("<", "&lt;").replace(">", "&gt;")
    return cleaned


def _has_valid_magic_bytes(raw: bytes) -> bool:
    """Verify magic bytes match JPEG, PNG, or WebP signatures."""
    if len(raw) < 12:
        return False
    is_jpeg = raw[:3] == b"\xff\xd8\xff"
    is_png = raw[:8] == b"\x89PNG\r\n\x1a\n"
    is_webp = raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    return is_jpeg or is_png or is_webp


def validate_and_sanitize_image(
    raw_bytes: bytes, max_bytes: int = 5 * 1024 * 1024
) -> SanitizedImage:
    """Validate uploaded image magic bytes, size, and decode; strip EXIF/GPS by re-encoding."""
    if not raw_bytes:
        raise ImageValidationError("Uploaded image file is empty.")
    if len(raw_bytes) > max_bytes:
        raise ImageValidationError(
            f"Image exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB."
        )
    if not _has_valid_magic_bytes(raw_bytes):
        raise ImageValidationError("Invalid image format. Only JPEG, PNG, and WebP are allowed.")

    # Guard against decompression bombs
    Image.MAX_IMAGE_PIXELS = 25_000_000

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in ALLOWED_IMAGE_MIME_TYPES:
                raise ImageValidationError(
                    "Unsupported image format. Only JPEG, PNG, and WebP are allowed."
                )
            mime_type = ALLOWED_IMAGE_MIME_TYPES[fmt]
            # Apply EXIF orientation to pixel data, then strip all metadata by re-encoding
            normalized = ImageOps.exif_transpose(img) or img
            if fmt == "JPEG" and normalized.mode not in ("RGB", "L"):
                normalized = normalized.convert("RGB")
            elif fmt in ("PNG", "WEBP") and normalized.mode == "P":
                normalized = normalized.convert("RGBA")

            clean_img = Image.new(normalized.mode, normalized.size)
            clean_img.paste(normalized)

            output = io.BytesIO()
            save_kwargs: dict[str, object] = {}
            if fmt == "JPEG":
                save_kwargs = {"quality": 88, "optimize": True}
            elif fmt == "WEBP":
                save_kwargs = {"quality": 88}
            clean_img.save(output, format=fmt, **save_kwargs)
            sanitized_bytes = output.getvalue()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Uploaded file is not a valid image.") from exc

    ext = ALLOWED_IMAGE_EXTENSIONS[mime_type]
    random_name = f"{uuid.uuid4().hex}{ext}"
    digest = hashlib.sha256(sanitized_bytes).hexdigest()
    return SanitizedImage(
        filename=random_name,
        content_type=mime_type,
        data=sanitized_bytes,
        sha256=digest,
    )


class SlidingWindowRateLimiter:
    """In-memory per-key sliding-window rate limiter for write and verification endpoints."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check_and_record(self, key: str, limit: int) -> tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[key]
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
            return False, retry_after
        bucket.append(now)
        return True, 0

    def reset(self) -> None:
        """Reset all counters (useful in tests)."""
        self._hits.clear()
