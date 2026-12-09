"""Web UI, demo seeding, and WCAG 2.1 AA accessibility structure tests."""

from __future__ import annotations

import re

from fastapi.testclient import TestClient


def _assert_wcag_structure(html: str, page_name: str) -> None:
    """Verify semantic landmarks, single h1, skip link, and form label associations."""
    assert "<header" in html, f"{page_name}: missing <header>"
    assert "<nav" in html, f"{page_name}: missing <nav>"
    assert '<main id="main-content"' in html, f"{page_name}: missing <main>"
    assert "<footer" in html, f"{page_name}: missing <footer>"
    assert 'href="#main-content"' in html, f"{page_name}: missing skip link"
    h1_count = len(re.findall(r"<h1\b", html))
    assert h1_count == 1, f"{page_name}: expected 1 <h1>, found {h1_count}"


def test_all_pages_accessible_and_demo_path_works_end_to_end(client: TestClient) -> None:
    # 1. Home & Report pages before seeding
    for path in ("/", "/report?type=lost", "/report?type=found", "/notifications", "/admin"):
        resp = client.get(path)
        assert resp.status_code == 200
        _assert_wcag_structure(resp.text, path)

    # 2. Load Demo Data via web UI form button
    seed_resp = client.post("/admin/seed", data={"reset": "false"}, follow_redirects=True)
    assert seed_resp.status_code == 200
    _assert_wcag_structure(seed_resp.text, "/admin?seeded")
    assert "IntakeAgent" in seed_resp.text
    assert "MatcherAgent" in seed_resp.text

    # 3. Inspect populated Home, Item, Match, Verify, Notifications pages
    home_html = client.get("/").text
    assert "Sony WH-1000XM5" in home_html
    assert 'alt="' in home_html or "View Score Breakdown" in home_html

    matches = client.get("/api/v1/matches").json()
    assert len(matches) >= 2
    match_id = matches[0]["id"]
    item_id = matches[0]["lost_item"]["id"]

    for path in (f"/items/{item_id}", f"/matches/{match_id}", f"/verify/{match_id}"):
        resp = client.get(path)
        assert resp.status_code == 200
        _assert_wcag_structure(resp.text, path)

    # Verify form labels on /report and /verify
    report_html = client.get("/report").text
    expected_report_fields = (
        "report_type",
        "title",
        "description",
        "image",
        "timestamp",
        "location_label",
        "lat",
        "lng",
        "contact_name",
        "contact_email",
    )
    for field_id in expected_report_fields:
        assert f'for="{field_id}"' in report_html, f"Missing <label for='{field_id}'>"

    verify_html = client.get(f"/verify/{match_id}").text
    for field_id in ("claimant_contact", "answer_0", "answer_1", "answer_2"):
        assert f'for="{field_id}"' in verify_html, f"Missing <label for='{field_id}'>"

    # 4. OpenAPI docs endpoint
    docs = client.get("/docs")
    assert docs.status_code == 200
