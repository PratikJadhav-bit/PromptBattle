"""Integration and agent tests: Gemini mocking, caching, fallback, and E2E state machine."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

from app.main import create_app
from app.models.enums import ReportType, WorkflowState
from app.models.schemas import ItemCreate, LocationSchema
from fastapi.testclient import TestClient

from tests.conftest import make_test_settings


def test_end_to_end_agentic_workflow_via_api(client: TestClient) -> None:
    """Verify full lifecycle from REPORTED through VERIFIED and NOTIFIED to RECOVERED."""
    now = datetime.now(UTC)

    # 1. Submit FOUND item
    found_resp = client.post(
        "/api/v1/items",
        json={
            "report_type": "found",
            "title": "Silver MacBook Pro 14 with Space Sticker",
            "description": (
                "Found a silver Apple MacBook Pro 14 laptop in a gray felt sleeve at "
                "Central Station cafe. Has a retro rocket sticker on the bottom shell and "
                "initials T.M. inside the sleeve pocket."
            ),
            "timestamp": (now - timedelta(hours=1)).isoformat(),
            "location": {"lat": 37.7793, "lng": -122.4192, "label": "Central Station Cafe"},
            "contact_email": "finder.pat@example.com",
            "contact_name": "Pat Finder",
        },
    )
    assert found_resp.status_code == 201

    # 2. Submit matching LOST item (triggers BackgroundTasks autonomous pipeline)
    lost_resp = client.post(
        "/api/v1/items",
        json={
            "report_type": "lost",
            "title": "Apple MacBook Pro 14 Silver in Gray Sleeve",
            "description": (
                "Lost my silver Apple MacBook Pro 14 inside a gray felt sleeve near "
                "Central Station. Has a retro rocket sticker underneath."
            ),
            "timestamp": (now - timedelta(hours=3)).isoformat(),
            "location": {"lat": 37.7790, "lng": -122.4189, "label": "Central Station North"},
            "contact_email": "owner.taylor@example.com",
            "contact_name": "Taylor Owner",
        },
    )
    assert lost_resp.status_code == 201
    lost_id = lost_resp.json()["id"]

    # 3. Background task ran; item detail should list ranked match in VERIFICATION_PENDING
    detail = client.get(f"/api/v1/items/{lost_id}").json()
    assert len(detail["matches"]) == 1
    match = detail["matches"][0]
    match_id = match["id"]
    assert match["status"] == "VERIFICATION_PENDING"
    assert match["score_breakdown"]["total_score"] >= 0.45

    # Notification center should contain initial MATCH_FOUND alert with masked contact
    notifs = client.get("/api/v1/notifications").json()
    assert any(
        n["match_id"] == match_id and n["notification_type"] == "match_found" for n in notifs
    )

    # 4. Fetch 3 verification questions
    challenge = client.get(f"/api/v1/matches/{match_id}/challenge").json()
    assert len(challenge["questions"]) == 3
    assert challenge["attempts_remaining"] == 3

    # 5. Submit accurate ownership answers
    verify_resp = client.post(
        f"/api/v1/matches/{match_id}/verify",
        json={
            "claimant_contact": "owner.taylor@example.com",
            "answers": [
                "Gray felt sleeve with initials T.M. in the pocket",
                "Retro rocket sticker on the bottom shell of the MacBook Pro",
                "Silver Apple MacBook Pro 14 laptop left at Central Station cafe",
            ],
        },
    )
    assert verify_resp.status_code == 200
    v_data = verify_resp.json()
    assert v_data["passed"] is True
    assert "finder.pat@example.com" in v_data["revealed_finder_contact"]

    # Match should now be NOTIFIED
    assert client.get(f"/api/v1/matches/{match_id}").json()["status"] == "NOTIFIED"

    # 6. Schedule safe handover
    handover_get = client.get(f"/api/v1/matches/{match_id}/handover").json()
    assert len(handover_get["suggested_locations"]) >= 2
    schedule_resp = client.post(
        f"/api/v1/matches/{match_id}/handover",
        json={
            "agreed_location": handover_get["suggested_locations"][0],
            "agreed_slot": handover_get["suggested_slots"][0],
        },
    )
    assert schedule_resp.status_code == 200
    assert schedule_resp.json()["status"] == "HANDOVER_SCHEDULED"

    # 7. Mark item RECOVERED
    recover_resp = client.post(f"/api/v1/matches/{match_id}/recover")
    assert recover_resp.status_code == 200
    assert recover_resp.json()["status"] == "RECOVERED"
    assert recover_resp.json()["recovered_at"] is not None

    # Cannot schedule handover again after RECOVERED (invalid transition -> 409)
    conflict = client.post(
        f"/api/v1/matches/{match_id}/handover",
        json={"agreed_location": "Library", "agreed_slot": "Tomorrow"},
    )
    assert conflict.status_code == 409

    # Audit trail recorded full progression
    audits = client.get("/api/v1/audit", params={"entity_id": match_id}).json()
    states = [a["to_state"] for a in audits]
    for expected in (
        "CANDIDATES_FOUND",
        "VERIFICATION_PENDING",
        "VERIFIED",
        "NOTIFIED",
        "HANDOVER_SCHEDULED",
        "RECOVERED",
    ):
        assert expected in states


def test_gemini_mocked_models_and_content_hash_caching(tmp_path: Path) -> None:
    """Verify Gemini SDK integration reads model names from config and caches by content_hash."""
    settings = make_test_settings(
        tmp_path,
        gemini_api_key="test-key",
        gemini_text_model="gemini-custom-flash",
        gemini_embedding_model="text-embedding-custom",
    )
    app = create_app(settings)
    services = app.state.services

    gen_mock = AsyncMock()
    gen_resp = MagicMock()
    gen_resp.text = (
        '{"category":"keys","brand":"Tile","colors":["black"],"material":"metal",'
        '"size":"small","distinguishing_marks":["red lanyard"],"condition":"good",'
        '"visible_text":[],"ai_alt_text":"Black car key on red lanyard",'
        '"verification_facts":["Tile tracker with red lanyard","Honda fob","Brass house key"]}'
    )
    gen_mock.return_value = gen_resp

    emb_mock = AsyncMock()
    emb_item = MagicMock()
    emb_item.values = [0.5, 0.5, 0.5, 0.5]
    emb_resp = MagicMock()
    emb_resp.embeddings = [emb_item]
    emb_mock.return_value = emb_resp

    fake_client = MagicMock()
    fake_client.aio.models.generate_content = gen_mock
    fake_client.aio.models.embed_content = emb_mock
    services.ai_client._client = fake_client

    report = ItemCreate(
        report_type=ReportType.FOUND,
        title="Black Honda Key with Red Lanyard",
        description="Found car key with a Tile tracker attached to a red fabric lanyard.",
        timestamp=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
        location=LocationSchema(lat=37.77, lng=-122.41, label="Main Street"),
        contact_email="finder@example.com",
        contact_name="Sam",
    )

    async def _run_twice() -> None:
        item1 = await services.orchestrator.submit_report(report)
        item2 = await services.orchestrator.submit_report(report)
        assert item1.attributes.brand == "Tile"
        assert item2.attributes.brand == "Tile"

    asyncio.run(_run_twice())

    # Because content_hash matched, Gemini should only be called ONCE for intake and ONCE for embed
    assert gen_mock.await_count == 1
    assert emb_mock.await_count == 1
    assert gen_mock.await_args is not None
    assert emb_mock.await_args is not None
    assert gen_mock.await_args.kwargs["model"] == "gemini-custom-flash"
    assert emb_mock.await_args.kwargs["model"] == "text-embedding-custom"


def test_graceful_fallback_when_gemini_fails(tmp_path: Path) -> None:
    """When Gemini raises an exception, app falls back seamlessly without crashing."""
    settings = make_test_settings(
        tmp_path,
        gemini_api_key="test-key",
        gemini_max_retries=0,
    )
    app = create_app(settings)
    services = app.state.services

    failing_client = MagicMock()
    failing_client.aio.models.generate_content = AsyncMock(side_effect=RuntimeError("API 503"))
    failing_client.aio.models.embed_content = AsyncMock(side_effect=RuntimeError("API 503"))
    services.ai_client._client = failing_client

    with TestClient(app) as c:
        seed = c.post("/api/v1/demo/seed")
        assert seed.status_code == 200
        assert seed.json()["seeded_items"] >= 4
        assert seed.json()["matches_created"] >= 2

        health = c.get("/healthz").json()
        assert health["ai_mode"] == "fallback"
        home = c.get("/")
        assert "Fallback Matcher Active" in home.text


def test_candidate_pre_filtering_by_time_window(tmp_path: Path) -> None:
    """Items outside match_time_window_hours are pre-filtered before scoring or embedding."""
    settings = make_test_settings(tmp_path, match_time_window_hours=24)
    app = create_app(settings)
    services = app.state.services
    now = datetime(2026, 6, 15, 12, 0, tzinfo=UTC)

    async def _test() -> None:
        old_found = await services.orchestrator.submit_report(
            ItemCreate(
                report_type=ReportType.FOUND,
                title="Black Sony Headphones",
                description="Black Sony wireless headphones found 10 days ago.",
                timestamp=now - timedelta(days=10),
                location=LocationSchema(lat=37.7793, lng=-122.4192, label="Library"),
                contact_email="old@example.com",
                contact_name="Old Finder",
            )
        )
        new_lost = await services.orchestrator.submit_report(
            ItemCreate(
                report_type=ReportType.LOST,
                title="Black Sony Headphones",
                description="Lost black Sony wireless headphones today.",
                timestamp=now,
                location=LocationSchema(lat=37.7793, lng=-122.4192, label="Library"),
                contact_email="new@example.com",
                contact_name="New Owner",
            )
        )
        matches = await services.orchestrator.run_autonomous_pipeline(new_lost.id)
        assert matches == []
        assert old_found.workflow_state == WorkflowState.REPORTED

    asyncio.run(_test())
