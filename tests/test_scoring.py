"""Unit tests for scoring math: haversine, time decay, cosine similarity, and weights."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from app.config import MatchWeights
from app.models.enums import ItemCategory, ReportType
from app.models.schemas import ItemInternal, LocationSchema, StructuredAttributes
from app.services.scoring import (
    compute_match_score,
    cosine_similarity,
    distance_proximity_score,
    haversine_km,
    structured_attribute_overlap,
    time_proximity_score,
)


def _sample_item(
    report_type: ReportType,
    lat: float,
    lng: float,
    ts: datetime,
    brand: str = "Sony",
    colors: list[str] | None = None,
    embedding: list[float] | None = None,
) -> ItemInternal:
    return ItemInternal(
        id=f"id_{report_type.value}",
        report_type=report_type,
        title="Sony Headphones",
        description="Black wireless headphones",
        timestamp=ts,
        location=LocationSchema(lat=lat, lng=lng, label="Test Location"),
        contact_email="user@example.com",
        contact_name="Test User",
        attributes=StructuredAttributes(
            category=ItemCategory.ELECTRONICS,
            brand=brand,
            colors=colors or ["black"],
            material="plastic",
            image_derived=True,
        ),
        embedding=embedding or [1.0, 0.0, 0.0],
        content_hash="abc123",
    )


def test_haversine_known_distances() -> None:
    assert haversine_km(37.7793, -122.4192, 37.7793, -122.4192) == pytest.approx(0.0, abs=1e-6)
    # Civic Center to Embarcadero in SF is ~2.46 km
    dist = haversine_km(37.7793, -122.4192, 37.7929, -122.3970)
    assert 2.0 < dist < 3.0


def test_distance_proximity_half_life() -> None:
    assert distance_proximity_score(0.0, half_life_km=5.0) == pytest.approx(1.0)
    assert distance_proximity_score(5.0, half_life_km=5.0) == pytest.approx(0.5, rel=1e-3)
    assert distance_proximity_score(20.0, half_life_km=5.0) < distance_proximity_score(
        5.0, half_life_km=5.0
    )


def test_time_proximity_decay_and_chronology_guard() -> None:
    lost_ts = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    same_time, gap0 = time_proximity_score(lost_ts, lost_ts, max_window_hours=720)
    later_3h, gap3 = time_proximity_score(lost_ts, lost_ts + timedelta(hours=3), 720)
    later_72h, gap72 = time_proximity_score(lost_ts, lost_ts + timedelta(hours=72), 720)
    found_way_before, gap_neg = time_proximity_score(lost_ts, lost_ts - timedelta(hours=10), 720)
    outside_window, _ = time_proximity_score(lost_ts, lost_ts + timedelta(hours=800), 720)

    assert gap0 == pytest.approx(0.0)
    assert gap3 == pytest.approx(3.0)
    assert gap72 == pytest.approx(72.0)
    assert gap_neg == pytest.approx(-10.0)
    assert same_time > later_3h > later_72h > 0.0
    assert found_way_before == 0.0
    assert outside_window == 0.0


def test_cosine_similarity_bounds() -> None:
    assert cosine_similarity([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == 0.0
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([1.0], [1.0, 2.0]) == 0.0


def test_structured_attribute_overlap_and_weighted_blend() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    lost = _sample_item(
        ReportType.LOST, lat=37.7793, lng=-122.4192, ts=now, embedding=[0.9, 0.1, 0.0]
    )
    found_good = _sample_item(
        ReportType.FOUND,
        lat=37.7800,
        lng=-122.4180,
        ts=now + timedelta(hours=2),
        embedding=[0.9, 0.1, 0.0],
    )
    found_bad = _sample_item(
        ReportType.FOUND,
        lat=34.0522,
        lng=-118.2437,
        ts=now - timedelta(hours=48),  # Found 2 days BEFORE lost
        brand="OtherBrand",
        colors=["pink"],
        embedding=[0.0, 0.0, 1.0],
    )

    assert structured_attribute_overlap(lost.attributes, found_good.attributes) > 0.85
    weights = MatchWeights()
    good_score = compute_match_score(lost, found_good, weights=weights)
    bad_score = compute_match_score(lost, found_bad, weights=weights)

    assert good_score.total_score > 0.85
    assert "Sony" in good_score.explanation
    assert bad_score.total_score <= 0.20
