"""Pydantic v2 request, internal, and public response schemas."""

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator

from app.models.enums import ItemCategory, NotificationType, ReportType, WorkflowState


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(UTC)


def _mask_email(email: str) -> str:
    """Mask an email address so raw PII is never exposed before verification."""
    if "@" not in email:
        return "***"
    local, domain = email.split("@", 1)
    prefix = local[:1] if local else "*"
    domain_parts = domain.split(".", 1)
    dom_prefix = domain_parts[0][:1] if domain_parts[0] else "*"
    dom_suffix = f".{domain_parts[1]}" if len(domain_parts) > 1 else ""
    return f"{prefix}***@{dom_prefix}***{dom_suffix}"


def _mask_name(name: str) -> str:
    """Mask a contact name to initial only."""
    cleaned = name.strip()
    if not cleaned:
        return "Anonymous"
    return f"{cleaned[0]}***"


class LocationSchema(BaseModel):
    """Geographic location with coordinates and human-readable label."""

    model_config = ConfigDict(extra="forbid")

    lat: float = Field(ge=-90.0, le=90.0)
    lng: float = Field(ge=-180.0, le=180.0)
    label: str = Field(min_length=2, max_length=200)

    @field_validator("label")
    @classmethod
    def strip_label(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if len(cleaned) < 2:
            raise ValueError("Location label must be at least 2 characters.")
        return cleaned


class StructuredAttributes(BaseModel):
    """Structured item attributes extracted from image + text by IntakeAgent."""

    model_config = ConfigDict(extra="ignore")

    category: ItemCategory = ItemCategory.OTHER
    brand: str | None = Field(default=None, max_length=80)
    colors: list[str] = Field(default_factory=list, max_length=10)
    material: str | None = Field(default=None, max_length=80)
    size: str | None = Field(default=None, max_length=80)
    distinguishing_marks: list[str] = Field(default_factory=list, max_length=15)
    condition: str | None = Field(default=None, max_length=80)
    visible_text: list[str] = Field(default_factory=list, max_length=15)
    ai_alt_text: str = Field(
        default="Uploaded item photograph for lost and found matching",
        max_length=400,
    )
    image_derived: bool = False


class ItemCreate(BaseModel):
    """Validated user input for creating a lost or found report."""

    model_config = ConfigDict(extra="forbid")

    report_type: ReportType
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    timestamp: datetime
    location: LocationSchema
    contact_email: EmailStr
    contact_name: str = Field(min_length=2, max_length=100)

    @field_validator("timestamp")
    @classmethod
    def ensure_timezone(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @field_validator("title", "description", "contact_name")
    @classmethod
    def normalize_whitespace(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("Field cannot be blank.")
        return cleaned


class ItemPublic(BaseModel):
    """Public representation of an item. NEVER contains verification_facts or raw PII."""

    model_config = ConfigDict(extra="ignore")

    id: str
    report_type: ReportType
    title: str
    description: str
    timestamp: datetime
    location: LocationSchema
    masked_contact: str
    image_url: str | None = None
    attributes: StructuredAttributes
    workflow_state: WorkflowState
    created_at: datetime
    updated_at: datetime


class ItemInternal(BaseModel):
    """Internal persisted item record containing private verification_facts and raw PII."""

    model_config = ConfigDict(extra="ignore")

    id: str
    report_type: ReportType
    title: str
    description: str
    timestamp: datetime
    location: LocationSchema
    contact_email: str
    contact_name: str
    image_key: str | None = None
    image_url: str | None = None
    attributes: StructuredAttributes = Field(default_factory=StructuredAttributes)
    verification_facts: list[str] = Field(default_factory=list)
    embedding: list[float] | None = None
    content_hash: str
    workflow_state: WorkflowState = WorkflowState.REPORTED
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def to_public(self) -> ItemPublic:
        """Project strictly public fields; never serialize verification_facts or raw contact."""
        return ItemPublic(
            id=self.id,
            report_type=self.report_type,
            title=self.title,
            description=self.description,
            timestamp=self.timestamp,
            location=self.location,
            masked_contact=f"{_mask_name(self.contact_name)} ({_mask_email(self.contact_email)})",
            image_url=self.image_url,
            attributes=self.attributes,
            workflow_state=self.workflow_state,
            created_at=self.created_at,
            updated_at=self.updated_at,
        )


class ScoreBreakdown(BaseModel):
    """Detailed multi-signal score breakdown for a candidate match."""

    embedding_similarity: float = Field(ge=0.0, le=1.0)
    attribute_overlap: float = Field(ge=0.0, le=1.0)
    image_attribute_agreement: float = Field(ge=0.0, le=1.0)
    time_proximity: float = Field(ge=0.0, le=1.0)
    distance_proximity: float = Field(ge=0.0, le=1.0)
    distance_km: float = Field(ge=0.0)
    time_gap_hours: float
    total_score: float = Field(ge=0.0, le=1.0)
    explanation: str = Field(min_length=1, max_length=500)


class MatchRecord(BaseModel):
    """Persisted match linking a lost item and a found item."""

    id: str
    lost_item_id: str
    found_item_id: str
    score_breakdown: ScoreBreakdown
    status: WorkflowState = WorkflowState.CANDIDATES_FOUND
    explanation: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)


class MatchPublic(BaseModel):
    """Public match view with projected public item summaries."""

    id: str
    lost_item: ItemPublic
    found_item: ItemPublic
    score_breakdown: ScoreBreakdown
    status: WorkflowState
    explanation: str
    created_at: datetime
    updated_at: datetime


class VerificationQuestion(BaseModel):
    """Ownership question shown to claimant without leaking the expected answer."""

    index: int = Field(ge=0, le=2)
    question: str = Field(min_length=5, max_length=300)


class VerificationChallengeInternal(BaseModel):
    """Internal verification challenge including attempt tracking."""

    match_id: str
    found_item_id: str
    questions: list[VerificationQuestion]
    attempts_used: int = 0
    max_attempts: int = 3
    locked_out: bool = False
    passed: bool = False
    last_confidence: float | None = None
    last_reasoning: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    def to_public(self) -> "VerificationChallengePublic":
        """Project challenge safely for API/UI consumption."""
        return VerificationChallengePublic(
            match_id=self.match_id,
            questions=self.questions,
            attempts_used=self.attempts_used,
            max_attempts=self.max_attempts,
            attempts_remaining=max(0, self.max_attempts - self.attempts_used),
            locked_out=self.locked_out,
            passed=self.passed,
        )


class VerificationChallengePublic(BaseModel):
    """Public verification challenge view."""

    match_id: str
    questions: list[VerificationQuestion]
    attempts_used: int
    max_attempts: int
    attempts_remaining: int
    locked_out: bool
    passed: bool


class VerificationSubmission(BaseModel):
    """Claimant answers submitted for ownership verification."""

    model_config = ConfigDict(extra="forbid")

    claimant_contact: EmailStr
    answers: list[str] = Field(min_length=3, max_length=3)

    @field_validator("answers")
    @classmethod
    def validate_answers(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for ans in values:
            text = " ".join(ans.split())
            if not text:
                raise ValueError("Each verification answer must be non-empty.")
            if len(text) > 500:
                raise ValueError("Each verification answer must be at most 500 characters.")
            cleaned.append(text)
        return cleaned


class VerificationResult(BaseModel):
    """Result returned after evaluating claimant answers."""

    match_id: str
    passed: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    attempts_remaining: int = Field(ge=0)
    locked_out: bool
    revealed_finder_contact: str | None = None
    revealed_owner_contact: str | None = None


class NotificationRecord(BaseModel):
    """In-app notification and email dispatch log entry."""

    id: str
    recipient_item_id: str
    recipient_masked: str
    match_id: str
    notification_type: NotificationType
    title: str
    message: str
    read: bool = False
    channel: str = "in_app+stub_email"
    created_at: datetime = Field(default_factory=utc_now)


class HandoverScheduleRequest(BaseModel):
    """User selection of safe handover location and time slot."""

    model_config = ConfigDict(extra="forbid")

    agreed_location: str = Field(min_length=3, max_length=200)
    agreed_slot: str = Field(min_length=3, max_length=120)

    @field_validator("agreed_location", "agreed_slot")
    @classmethod
    def strip_fields(cls, value: str) -> str:
        return " ".join(value.split())


class HandoverRecord(BaseModel):
    """Handover coordination state for a verified match."""

    match_id: str
    suggested_locations: list[str]
    suggested_slots: list[str]
    agreed_location: str | None = None
    agreed_slot: str | None = None
    status: WorkflowState = WorkflowState.NOTIFIED
    recovered_at: datetime | None = None
    updated_at: datetime = Field(default_factory=utc_now)


class AuditEvent(BaseModel):
    """Persisted audit trail entry for every agent decision & state transition."""

    id: str
    entity_type: str
    entity_id: str
    from_state: WorkflowState | None = None
    to_state: WorkflowState
    agent_name: str
    summary: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=utc_now)


class DemoSeedResponse(BaseModel):
    """Response returned when seeding realistic demo data."""

    seeded_items: int
    matches_created: int
    message: str


class HealthResponse(BaseModel):
    """Health check payload."""

    status: str
    app_name: str
    environment: str
    repository_backend: str
    storage_backend: str
    ai_mode: str
    fallback_reason: str | None = None
