"""Server-rendered accessible Jinja2 web views and sanitized media serving."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from app.agents.orchestrator import InvalidTransitionError
from app.dependencies import (
    AppServices,
    enforce_verify_rate_limit,
    enforce_write_rate_limit,
    get_services,
)
from app.models.enums import ReportType
from app.models.schemas import (
    HandoverScheduleRequest,
    ItemCreate,
    LocationSchema,
    MatchPublic,
    MatchRecord,
    VerificationSubmission,
)
from app.services.security import ImageValidationError

TEMPLATES_DIR = Path(__file__).resolve().parent.parent.parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["Web UI"])


def _base_context(request: Request, services: AppServices, **extra: Any) -> dict[str, Any]:
    return {
        "request": request,
        "app_name": services.settings.app_name,
        "fallback_active": services.ai_client.fallback_active,
        "fallback_reason": services.ai_client.fallback_reason,
        **extra,
    }


async def _project_matches(
    services: AppServices, records: list[MatchRecord]
) -> list[MatchPublic]:
    if not records:
        return []
    ids = [m.lost_item_id for m in records] + [m.found_item_id for m in records]
    items_map = await services.repository.get_items_by_ids(ids)
    out: list[MatchPublic] = []
    for m in records:
        lost = items_map.get(m.lost_item_id)
        found = items_map.get(m.found_item_id)
        if lost and found:
            out.append(
                MatchPublic(
                    id=m.id,
                    lost_item=lost.to_public(),
                    found_item=found.to_public(),
                    score_breakdown=m.score_breakdown,
                    status=m.status,
                    explanation=m.explanation,
                    created_at=m.created_at,
                    updated_at=m.updated_at,
                )
            )
    return out


@router.get("/", response_class=HTMLResponse)
async def home_page(
    request: Request,
    services: Annotated[AppServices, Depends(get_services)],
    q: Annotated[str | None, Query(max_length=120)] = None,
) -> HTMLResponse:
    found_items = await services.repository.list_items(
        report_type=ReportType.FOUND, query=q, limit=24
    )
    matches = await services.repository.list_all_matches(limit=6)
    projected_matches = await _project_matches(services, matches)
    notifications = await services.repository.list_notifications(limit=50)
    unread_count = sum(1 for n in notifications if not n.read)

    return templates.TemplateResponse(
        request,
        "home.html",
        _base_context(
            request,
            services,
            found_items=[item.to_public() for item in found_items],
            recent_matches=projected_matches,
            search_query=q or "",
            unread_count=unread_count,
        ),
    )


@router.get("/report", response_class=HTMLResponse)
async def report_form_page(
    request: Request,
    services: Annotated[AppServices, Depends(get_services)],
    type: str = "lost",
) -> HTMLResponse:
    selected_type = ReportType.FOUND.value if type == "found" else ReportType.LOST.value
    default_ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M")
    return templates.TemplateResponse(
        request,
        "report.html",
        _base_context(
            request,
            services,
            selected_type=selected_type,
            default_ts=default_ts,
            errors=[],
            form_data={},
        ),
    )


@router.post(
    "/report",
    response_class=HTMLResponse,
    dependencies=[Depends(enforce_write_rate_limit)],
)
async def submit_report_form(
    request: Request,
    background_tasks: BackgroundTasks,
    services: Annotated[AppServices, Depends(get_services)],
    report_type: Annotated[str, Form()] = "lost",
    title: Annotated[str, Form()] = "",
    description: Annotated[str, Form()] = "",
    timestamp: Annotated[str, Form()] = "",
    lat: Annotated[str, Form()] = "37.7793",
    lng: Annotated[str, Form()] = "-122.4192",
    location_label: Annotated[str, Form()] = "",
    contact_email: Annotated[str, Form()] = "",
    contact_name: Annotated[str, Form()] = "",
    image: Annotated[UploadFile | None, File()] = None,
) -> Response:
    errors: list[str] = []
    form_data = {
        "report_type": report_type,
        "title": title,
        "description": description,
        "timestamp": timestamp,
        "lat": lat,
        "lng": lng,
        "location_label": location_label,
        "contact_email": contact_email,
        "contact_name": contact_name,
    }

    try:
        parsed_ts = datetime.fromisoformat(timestamp) if timestamp else datetime.now(UTC)
        parsed_lat = float(lat)
        parsed_lng = float(lng)
        payload = ItemCreate(
            report_type=ReportType(report_type),
            title=title,
            description=description,
            timestamp=parsed_ts,
            location=LocationSchema(lat=parsed_lat, lng=parsed_lng, label=location_label),
            contact_email=contact_email,
            contact_name=contact_name,
        )
    except (ValueError, ValidationError) as exc:
        if isinstance(exc, ValidationError):
            errors = [
                f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}"
                for err in exc.errors()
            ]
        else:
            errors = [str(exc)]
        return templates.TemplateResponse(
            request,
            "report.html",
            _base_context(
                request,
                services,
                selected_type=report_type,
                default_ts=timestamp or datetime.now(UTC).strftime("%Y-%m-%dT%H:%M"),
                errors=errors,
                form_data=form_data,
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )

    raw_image: bytes | None = None
    if image is not None and image.filename:
        raw_image = await image.read(services.settings.max_upload_bytes + 1)
        if len(raw_image) > services.settings.max_upload_bytes:
            errors = ["Uploaded image exceeds the 5 MB size limit."]
            return templates.TemplateResponse(
                request,
                "report.html",
                _base_context(
                    request,
                    services,
                    selected_type=report_type,
                    default_ts=timestamp,
                    errors=errors,
                    form_data=form_data,
                ),
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            )

    try:
        item = await services.orchestrator.submit_report(report=payload, image_bytes=raw_image)
    except ImageValidationError as exc:
        return templates.TemplateResponse(
            request,
            "report.html",
            _base_context(
                request,
                services,
                selected_type=report_type,
                default_ts=timestamp,
                errors=[str(exc)],
                form_data=form_data,
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )

    background_tasks.add_task(services.orchestrator.run_autonomous_pipeline, item.id)
    return RedirectResponse(url=f"/items/{item.id}", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/items/{item_id}", response_class=HTMLResponse)
async def item_detail_page(
    request: Request,
    item_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HTMLResponse:
    item = await services.repository.get_item(item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item not found.")
    matches = await services.repository.list_matches_for_item(item_id)
    projected_matches = await _project_matches(services, matches)
    audit_events = await services.repository.list_audit_events(entity_id=item_id, limit=25)
    return templates.TemplateResponse(
        request,
        "item_detail.html",
        _base_context(
            request,
            services,
            item=item.to_public(),
            matches=projected_matches,
            audit_events=audit_events,
        ),
    )


@router.get("/matches/{match_id}", response_class=HTMLResponse)
async def match_detail_page(
    request: Request,
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HTMLResponse:
    match = await services.repository.get_match(match_id)
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    projected = await _project_matches(services, [match])
    if not projected:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match items missing.")
    challenge = await services.orchestrator.get_or_prepare_challenge(match_id)
    handover = await services.repository.get_handover(match_id)
    audit_events = await services.repository.list_audit_events(entity_id=match_id, limit=25)
    return templates.TemplateResponse(
        request,
        "match_detail.html",
        _base_context(
            request,
            services,
            match=projected[0],
            challenge=challenge.to_public() if challenge else None,
            handover=handover,
            audit_events=audit_events,
        ),
    )


@router.get("/verify/{match_id}", response_class=HTMLResponse)
async def verify_page(
    request: Request,
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HTMLResponse:
    match = await services.repository.get_match(match_id)
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    projected = await _project_matches(services, [match])
    challenge = await services.orchestrator.get_or_prepare_challenge(match_id)
    if not projected or challenge is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Challenge missing.")
    return templates.TemplateResponse(
        request,
        "verify.html",
        _base_context(
            request,
            services,
            match=projected[0],
            challenge=challenge.to_public(),
            result=None,
            errors=[],
        ),
    )


@router.post(
    "/verify/{match_id}",
    response_class=HTMLResponse,
    dependencies=[Depends(enforce_verify_rate_limit)],
)
async def verify_submit_form(
    request: Request,
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
    claimant_contact: Annotated[str, Form()] = "",
    answer_0: Annotated[str, Form()] = "",
    answer_1: Annotated[str, Form()] = "",
    answer_2: Annotated[str, Form()] = "",
) -> HTMLResponse:
    match = await services.repository.get_match(match_id)
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    projected = await _project_matches(services, [match])
    challenge = await services.orchestrator.get_or_prepare_challenge(match_id)
    if not projected or challenge is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Challenge missing.")

    try:
        submission = VerificationSubmission(
            claimant_contact=claimant_contact,
            answers=[answer_0, answer_1, answer_2],
        )
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(part) for part in err['loc'])}: {err['msg']}" for err in exc.errors()
        ]
        return templates.TemplateResponse(
            request,
            "verify.html",
            _base_context(
                request,
                services,
                match=projected[0],
                challenge=challenge.to_public(),
                result=None,
                errors=errors,
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )

    result = await services.orchestrator.verify_claim(match_id=match_id, submission=submission)
    refreshed_match = await services.repository.get_match(match_id)
    refreshed_proj = await _project_matches(services, [refreshed_match] if refreshed_match else [])
    refreshed_challenge = await services.repository.get_challenge(match_id)
    return templates.TemplateResponse(
        request,
        "verify.html",
        _base_context(
            request,
            services,
            match=refreshed_proj[0] if refreshed_proj else projected[0],
            challenge=(
                refreshed_challenge.to_public()
                if refreshed_challenge
                else challenge.to_public()
            ),
            result=result,
            errors=[],
        ),
    )


@router.get("/notifications", response_class=HTMLResponse)
async def notifications_page(
    request: Request,
    services: Annotated[AppServices, Depends(get_services)],
) -> HTMLResponse:
    notifications = await services.repository.list_notifications(limit=100)
    matches = await services.repository.list_all_matches(limit=50)
    projected_matches = await _project_matches(services, matches)
    return templates.TemplateResponse(
        request,
        "notifications.html",
        _base_context(
            request,
            services,
            notifications=notifications,
            matches=projected_matches,
        ),
    )


@router.post(
    "/notifications/{notification_id}/read",
    dependencies=[Depends(enforce_write_rate_limit)],
)
async def notifications_mark_read_form(
    notification_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> RedirectResponse:
    await services.repository.mark_notification_read(notification_id)
    return RedirectResponse(url="/notifications", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/handover/{match_id}", response_class=HTMLResponse)
async def handover_page(
    request: Request,
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> HTMLResponse:
    match = await services.repository.get_match(match_id)
    if match is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")
    projected = await _project_matches(services, [match])
    handover = await services.repository.get_handover(match_id)
    if not projected or handover is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Handover becomes available after ownership verification passes.",
        )
    return templates.TemplateResponse(
        request,
        "handover.html",
        _base_context(
            request,
            services,
            match=projected[0],
            handover=handover,
            lost_contact_raw=projected[0].lost_item.masked_contact,
            errors=[],
        ),
    )


@router.post(
    "/handover/{match_id}",
    response_class=HTMLResponse,
    dependencies=[Depends(enforce_write_rate_limit)],
)
async def handover_schedule_form(
    request: Request,
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
    agreed_location: Annotated[str, Form()] = "",
    agreed_slot: Annotated[str, Form()] = "",
) -> Response:
    try:
        req = HandoverScheduleRequest(agreed_location=agreed_location, agreed_slot=agreed_slot)
        await services.orchestrator.schedule_handover(match_id=match_id, req=req)
    except (ValidationError, InvalidTransitionError) as exc:
        match = await services.repository.get_match(match_id)
        projected = await _project_matches(services, [match] if match else [])
        handover = await services.repository.get_handover(match_id)
        return templates.TemplateResponse(
            request,
            "handover.html",
            _base_context(
                request,
                services,
                match=projected[0] if projected else None,
                handover=handover,
                errors=[str(exc)],
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
        )
    return RedirectResponse(url=f"/handover/{match_id}", status_code=status.HTTP_303_SEE_OTHER)


@router.post(
    "/handover/{match_id}/recover",
    dependencies=[Depends(enforce_write_rate_limit)],
)
async def handover_recover_form(
    match_id: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> RedirectResponse:
    try:
        await services.orchestrator.mark_recovered(match_id=match_id)
    except InvalidTransitionError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    return RedirectResponse(url=f"/handover/{match_id}", status_code=status.HTTP_303_SEE_OTHER)


@router.get("/admin", response_class=HTMLResponse)
async def admin_page(
    request: Request,
    services: Annotated[AppServices, Depends(get_services)],
    seeded: str | None = None,
) -> HTMLResponse:
    audit_events = await services.repository.list_audit_events(limit=200)
    items = await services.repository.list_items(limit=100)
    matches = await services.repository.list_all_matches(limit=100)
    return templates.TemplateResponse(
        request,
        "admin.html",
        _base_context(
            request,
            services,
            audit_events=audit_events,
            item_count=len(items),
            match_count=len(matches),
            seeded_notice=seeded,
        ),
    )


@router.post("/admin/seed", dependencies=[Depends(enforce_write_rate_limit)])
async def admin_seed_form(
    services: Annotated[AppServices, Depends(get_services)],
    reset: Annotated[str, Form()] = "false",
) -> RedirectResponse:
    result = await services.orchestrator.seed_demo_data(reset=(reset.lower() == "true"))
    return RedirectResponse(
        url=f"/admin?seeded={result.seeded_items}_items_{result.matches_created}_matches",
        status_code=status.HTTP_303_SEE_OTHER,
    )


@router.get("/media/{filename}")
async def serve_media(
    filename: str,
    services: Annotated[AppServices, Depends(get_services)],
) -> Response:
    """Serve sanitized uploaded images safely with strict content-type headers."""
    clean_name = Path(filename).name
    if clean_name != filename or ".." in filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid filename.")
    data = await services.storage.read(clean_name)
    if data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Image not found.")

    suffix = Path(clean_name).suffix.lower()
    media_type = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(suffix, "application/octet-stream")

    return Response(
        content=data,
        media_type=media_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "public, max-age=86400",
        },
    )
