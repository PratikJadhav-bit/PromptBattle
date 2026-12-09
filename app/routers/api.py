"""JSON REST API endpoints with strict Pydantic v2 contracts and OpenAPI docs."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from pydantic import BaseModel, EmailStr, ValidationError

from app.agents.orchestrator import InvalidTransitionError
from app.dependencies import (
    AppServices,
    enforce_verify_rate_limit,
    enforce_write_rate_limit,
    get_services,
)
from app.models.enums import ReportType
from app.models.schemas import (
    AuditEvent,
    DemoSeedResponse,
    HandoverRecord,
    HandoverScheduleRequest,
    HealthResponse,
    ItemCreate,
    ItemPublic,
    LocationSchema,
    MatchPublic,
    MatchRecord,
    NotificationRecord,
    VerificationChallengePublic,
    VerificationResult,
    VerificationSubmission,
)
from app.services.security import ImageValidationError

router = APIRouter(tags=["API"])


class ItemDetailResponse(BaseModel):
    """Public item detail payload bundled with its ranked matches."""

    item: ItemPublic
    matches: list[MatchPublic]


async def _project_matches(
    services: AppServices, records: list[MatchRecord]
) -> list[MatchPublic]:
    """Batch-fetch linked items (no N+1 reads) and project strictly public match models."""
    if not records:
        return []
    item_ids: list[str] = []
    for rec in records:
        item_ids.append(rec.lost_item_id)
        item_ids.append(rec.found_item_id)
    items_map = await services.repository.get_items_by_ids(item_ids)

    projected: list[MatchPublic] = []
    for rec in records:
        lost = items_map.get(rec.lost_item_id)
        found = items_map.get(rec.found_item_id)
        if lost is None or found is None:
            continue
        projected.append(
            MatchPublic(
                id=rec.id,
                lost_item=lost.to_public(),
                found_item=found.to_public(),
                score_breakdown=rec.score_breakdown,
                status=rec.status,
                explanation=rec.explanation,
                created_at=rec.created_at,
                updated_at=rec.updated_at,
            )
        )
    return projected


@router.get("/healthz", response_model=HealthResponse, summary="Cloud Run health check")
async def healthz(services: Annotated[AppServices, Depends(get_services)]) -> HealthResponse:
    """Return service health and active backend/AI mode."""
    return HealthResponse(
        status="ok",
        app_name=services.settings.app_name,
        environment=services.settings.environment,
        repository_backend=services.settings.repository_backend,
        storage_backend=services.settings.storage_backend,
        ai_mode="fallback" if services.ai_client.fallback_active else "gemini",
        fallback_reason=services.ai_client.fallback_reason,
    )


@router.post(
    "/api/v1/items",
    response_model=ItemPublic,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Submit a lost or found item report (JSON)",
)
async def create_item_json(
    payload: ItemCreate,
    background_tasks: BackgroundTasks,
    services: Annotated[AppServices, Depends(get_services)],
) -> ItemPublic:
    """Create a report and trigger autonomous matching & notification in the background."""
    item = await services.orchestrator.submit_report(report=payload)
    background_tasks.add_task(services.orchestrator.run_autonomous_pipeline, item.id)
    return item.to_public()


@router.post(
    "/api/v1/items/upload",
    response_model=ItemPublic,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Submit a lost or found item report with an optional image upload",
)
async def create_item_multipart(
    background_tasks: BackgroundTasks,
    services: Annotated[AppServices, Depends(get_services)],
    report_type: Annotated[ReportType, Form()],
    title: Annotated[str, Form()],
    description: Annotated[str, Form()],
    timestamp: Annotated[datetime, Form()],
    lat: Annotated[float, Form()],
    lng: Annotated[float, Form()],
    location_label: Annotated[str, Form()],
    contact_email: Annotated[EmailStr, Form()],
    contact_name: Annotated[str, Form()],
    image: Annotated[UploadFile | None, File()] = None,
) -> ItemPublic:
    """Create a report with validated/EXIF-stripped image upload and run autonomous pipeline."""
    try:
        payload = ItemCreate(
            report_type=report_type,
            title=title,
            description=description,
            timestamp=timestamp,
            location=LocationSchema(lat=lat, lng=lng, label=location_label),
            contact_email=contact_email,
            contact_name=contact_name,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.errors(),
        ) from exc

    raw_image: bytes | None = None
    if image is not None and image.filename:
        raw_image = await image.read(services.settings.max_upload_bytes + 1)
        if len(raw_image) > services.settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Uploaded image exceeds maximum 5 MB limit.",
            )

    try:
        item = await services.orchestrator.submit_report(report=payload, image_bytes=raw_image)
    except ImageValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    background_tasks.add_task(services.orchestrator.run_autonomous_pipeline, item.id)
    return item.to_public()


@router.get("/api/v1/items", response_model=list[ItemPublic], summary="Browse public item reports")
async def list_items(
    services: Annotated[AppServices, Depends(get_services)],
    report_type: ReportType | None = None,
    q: Annotated[str | None, Query(max_length=120)] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[ItemPublic]:
    """List items using strictly public schemas (no verification_facts or raw contacts)."""
    items = await services.repository.list_items(report_type=report_type, query=q, limit=limit)
    return [item.to_public() for item in items]


@router.get(
    "/api/v1/items/{item_id}",
    response_model=ItemDetailResponse,
    summary="Get item details and ranked candidate matches",
)
async def get_item_detail(
    item_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> ItemDetailResponse:
    item = await services.repository.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found.")
    matches = await services.repository.list_matches_for_item(item_id)
    public_matches = await _project_matches(services, matches)
    return ItemDetailResponse(item=item.to_public(), matches=public_matches)


@router.get("/api/v1/matches", response_model=list[MatchPublic], summary="List all ranked matches")
async def list_matches(
    services: Annotated[AppServices, Depends(get_services)],
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> list[MatchPublic]:
    records = await services.repository.list_all_matches(limit=limit)
    return await _project_matches(services, records)


@router.get(
    "/api/v1/matches/{match_id}",
    response_model=MatchPublic,
    summary="Get ranked match score breakdown",
)
async def get_match(
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> MatchPublic:
    rec = await services.repository.get_match(match_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    projected = await _project_matches(services, [rec])
    if not projected:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match items missing.")
    return projected[0]


@router.get(
    "/api/v1/matches/{match_id}/challenge",
    response_model=VerificationChallengePublic,
    summary="Get 3 ownership verification questions for a match",
)
async def get_verification_challenge(
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> VerificationChallengePublic:
    challenge = await services.orchestrator.get_or_prepare_challenge(match_id)
    if challenge is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    return challenge.to_public()


@router.post(
    "/api/v1/matches/{match_id}/verify",
    response_model=VerificationResult,
    dependencies=[Depends(enforce_verify_rate_limit)],
    summary="Submit ownership verification answers",
)
async def submit_verification(
    match_id: str,
    payload: VerificationSubmission,
    services: Annotated[AppServices, Depends(get_services)],
) -> VerificationResult:
    try:
        return await services.orchestrator.verify_claim(match_id=match_id, submission=payload)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get(
    "/api/v1/notifications",
    response_model=list[NotificationRecord],
    summary="List in-app notifications",
)
async def list_notifications(
    services: Annotated[AppServices, Depends(get_services)],
) -> list[NotificationRecord]:
    return await services.repository.list_notifications(limit=100)


@router.post(
    "/api/v1/notifications/{notification_id}/read",
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Mark notification as read",
)
async def mark_notification_read(
    notification_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> dict[str, bool]:
    updated = await services.repository.mark_notification_read(notification_id)
    if not updated:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Notification not found.")
    return {"read": True}


@router.get(
    "/api/v1/matches/{match_id}/handover",
    response_model=HandoverRecord,
    summary="Get handover proposal or agreed schedule",
)
async def get_handover(
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HandoverRecord:
    handover = await services.repository.get_handover(match_id)
    if handover is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Handover record not found. Verification must pass first.",
        )
    return handover


@router.post(
    "/api/v1/matches/{match_id}/handover",
    response_model=HandoverRecord,
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Schedule safe public handover location and time slot",
)
async def schedule_handover(
    match_id: str,
    payload: HandoverScheduleRequest,
    services: Annotated[AppServices, Depends(get_services)],
) -> HandoverRecord:
    try:
        return await services.orchestrator.schedule_handover(match_id=match_id, req=payload)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/api/v1/matches/{match_id}/recover",
    response_model=HandoverRecord,
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Confirm item recovery completion",
)
async def mark_recovered(
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HandoverRecord:
    try:
        return await services.orchestrator.mark_recovered(match_id=match_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/api/v1/demo/seed",
    response_model=DemoSeedResponse,
    dependencies=[Depends(enforce_write_rate_limit)],
    summary="Seed realistic demo items and run autonomous matching",
)
async def seed_demo(
    services: Annotated[AppServices, Depends(get_services)],
    reset: bool = False,
) -> DemoSeedResponse:
    return await services.orchestrator.seed_demo_data(reset=reset)


@router.get("/api/v1/audit", response_model=list[AuditEvent], summary="View agent audit trail")
async def list_audit_events(
    services: Annotated[AppServices, Depends(get_services)],
    entity_id: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
) -> list[AuditEvent]:
    return await services.repository.list_audit_events(entity_id=entity_id, limit=limit)
