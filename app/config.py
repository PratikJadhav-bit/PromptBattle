"""Application configuration powered by pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MatchWeights(BaseModel):
    """Weights used to blend multi-modal match signals."""

    embedding: float = Field(default=0.40, ge=0.0, le=1.0)
    attributes: float = Field(default=0.25, ge=0.0, le=1.0)
    image_attributes: float = Field(default=0.15, ge=0.0, le=1.0)
    time: float = Field(default=0.10, ge=0.0, le=1.0)
    distance: float = Field(default=0.10, ge=0.0, le=1.0)


class Settings(BaseSettings):
    """Typed environment configuration for FindIt Detective."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "FindIt Detective"
    environment: Literal["development", "production", "test"] = "development"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: str = "INFO"

    # Google Gemini API settings (model names read from config, never hardcoded)
    gemini_api_key: SecretStr | None = None
    gemini_vision_model: str = "gemini-2.5-flash"
    gemini_text_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "text-embedding-004"
    gemini_timeout_seconds: float = Field(default=15.0, ge=1.0, le=120.0)
    gemini_max_concurrency: int = Field(default=5, ge=1, le=50)
    gemini_max_retries: int = Field(default=3, ge=0, le=6)

    # Persistence & Storage backends
    repository_backend: Literal["memory", "firestore"] = "memory"
    storage_backend: Literal["local", "gcs"] = "local"
    local_storage_dir: str = "uploads"
    gcp_project_id: str | None = None
    firestore_database: str = "(default)"
    gcs_bucket_name: str | None = None

    # Matching & Verification tuning
    match_time_window_hours: int = Field(default=720, ge=1, le=8760)
    match_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    match_half_life_km: float = Field(default=5.0, gt=0.0)
    match_weight_embedding: float = Field(default=0.40, ge=0.0, le=1.0)
    match_weight_attributes: float = Field(default=0.25, ge=0.0, le=1.0)
    match_weight_image_attributes: float = Field(default=0.15, ge=0.0, le=1.0)
    match_weight_time: float = Field(default=0.10, ge=0.0, le=1.0)
    match_weight_distance: float = Field(default=0.10, ge=0.0, le=1.0)
    max_verification_attempts: int = Field(default=3, ge=1, le=10)

    # Security & Rate Limiting
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=10 * 1024 * 1024)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8080", "http://127.0.0.1:8080"]
    )
    rate_limit_writes_per_minute: int = Field(default=30, ge=1, le=1000)
    rate_limit_verify_per_minute: int = Field(default=10, ge=1, le=100)
    email_provider: Literal["stub", "smtp"] = "stub"

    @property
    def match_weights(self) -> MatchWeights:
        """Return configured match score weights."""
        return MatchWeights(
            embedding=self.match_weight_embedding,
            attributes=self.match_weight_attributes,
            image_attributes=self.match_weight_image_attributes,
            time=self.match_weight_time,
            distance=self.match_weight_distance,
        )

    @property
    def has_gemini_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings (primarily for unit tests)."""
    get_settings.cache_clear()
