"""Deterministic multi-signal scoring math for lost/found candidate matching."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, datetime

from app.config import MatchWeights
from app.models.schemas import ItemInternal, ScoreBreakdown, StructuredAttributes

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lng2 - lng1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def distance_proximity_score(distance_km: float, half_life_km: float = 5.0) -> float:
    """Exponential decay distance score in [0, 1]; 1.0 at 0 km, 0.5 at half_life_km."""
    if distance_km <= 0.0:
        return 1.0
    decay_rate = math.log(2.0) / max(0.1, half_life_km)
    return max(0.0, min(1.0, math.exp(-decay_rate * distance_km)))


def time_proximity_score(
    lost_ts: datetime,
    found_ts: datetime,
    max_window_hours: int = 720,
) -> tuple[float, float]:
    """Score temporal consistency and proximity; found should occur after lost.

    Returns (score in [0, 1], signed gap in hours = found - lost).
    A found item reported more than 2 hours before the lost timestamp receives 0.0.
    Small clock/memory skew within [-2h, 0h) is mildly penalized.
    """
    t_lost = lost_ts if lost_ts.tzinfo else lost_ts.replace(tzinfo=UTC)
    t_found = found_ts if found_ts.tzinfo else found_ts.replace(tzinfo=UTC)
    gap_hours = (t_found - t_lost).total_seconds() / 3600.0

    if gap_hours < -2.0:
        return 0.0, gap_hours
    if gap_hours < 0.0:
        # Minor user recall skew (<2 hours)
        return 0.65, gap_hours
    if gap_hours > max_window_hours:
        return 0.0, gap_hours

    # Half-life at 48 hours for responsive decay while keeping week-old items viable
    half_life_hours = min(48.0, max(12.0, max_window_hours / 6.0))
    decay = math.exp(-math.log(2.0) * gap_hours / half_life_hours)
    return max(0.0, min(1.0, decay)), gap_hours


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute clamped cosine similarity in [0, 1] between two numeric vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    raw = dot / (norm_a * norm_b)
    return max(0.0, min(1.0, raw))


def _norm_token(value: str | None) -> str:
    return " ".join(value.lower().split()) if value else ""


def _jaccard(set_a: set[str], set_b: set[str]) -> float:
    if not set_a or not set_b:
        return 0.0
    union = set_a | set_b
    return len(set_a & set_b) / len(union) if union else 0.0


def structured_attribute_overlap(a: StructuredAttributes, b: StructuredAttributes) -> float:
    """Compute structured attribute agreement in [0, 1]."""
    points = 0.0
    possible = 0.0

    # Category match is high signal
    possible += 0.35
    if a.category == b.category:
        points += 0.35

    # Brand match
    brand_a = _norm_token(a.brand)
    brand_b = _norm_token(b.brand)
    if brand_a and brand_b:
        possible += 0.25
        if brand_a == brand_b or brand_a in brand_b or brand_b in brand_a:
            points += 0.25
    elif brand_a or brand_b:
        possible += 0.15

    # Colors overlap
    colors_a = {_norm_token(c) for c in a.colors if _norm_token(c)}
    colors_b = {_norm_token(c) for c in b.colors if _norm_token(c)}
    if colors_a and colors_b:
        possible += 0.20
        points += 0.20 * _jaccard(colors_a, colors_b)
    elif colors_a or colors_b:
        possible += 0.10

    # Material overlap
    mat_a = _norm_token(a.material)
    mat_b = _norm_token(b.material)
    if mat_a and mat_b:
        possible += 0.10
        if mat_a == mat_b or mat_a in mat_b or mat_b in mat_a:
            points += 0.10

    # Distinguishing marks & visible text
    marks_a = {_norm_token(m) for m in (a.distinguishing_marks + a.visible_text) if _norm_token(m)}
    marks_b = {_norm_token(m) for m in (b.distinguishing_marks + b.visible_text) if _norm_token(m)}
    if marks_a and marks_b:
        possible += 0.10
        # Token-level overlap for partial phrase matches
        tokens_a = {tok for phrase in marks_a for tok in phrase.split() if len(tok) > 2}
        tokens_b = {tok for phrase in marks_b for tok in phrase.split() if len(tok) > 2}
        points += 0.10 * _jaccard(tokens_a, tokens_b)

    if possible == 0.0:
        return 0.0
    return max(0.0, min(1.0, points / possible))


def image_attribute_agreement(a: StructuredAttributes, b: StructuredAttributes) -> float:
    """Measure agreement specifically when at least one side has image-derived attributes."""
    if not (a.image_derived or b.image_derived):
        # Neutral baseline when neither item includes a photograph
        return structured_attribute_overlap(a, b) * 0.7

    colors_a = {_norm_token(c) for c in a.colors if _norm_token(c)}
    colors_b = {_norm_token(c) for c in b.colors if _norm_token(c)}
    color_sim = _jaccard(colors_a, colors_b)

    cat_sim = 1.0 if a.category == b.category else 0.0
    brand_a = _norm_token(a.brand)
    brand_b = _norm_token(b.brand)
    brand_sim = 1.0 if (brand_a and brand_b and (brand_a in brand_b or brand_b in brand_a)) else 0.0

    if brand_a and brand_b:
        return 0.45 * cat_sim + 0.35 * color_sim + 0.20 * brand_sim
    return 0.55 * cat_sim + 0.45 * color_sim


def build_match_explanation(
    lost: ItemInternal,
    found: ItemInternal,
    attr_score: float,
    distance_km: float,
    gap_hours: float,
) -> str:
    """Create a concise human-readable explanation for why two items matched."""
    reasons: list[str] = []
    if lost.attributes.category == found.attributes.category:
        reasons.append(f"same category ({found.attributes.category.value.replace('_', ' ')})")
    if (
        lost.attributes.brand
        and found.attributes.brand
        and lost.attributes.brand.lower() == found.attributes.brand.lower()
    ):
        reasons.append(f"same brand ({found.attributes.brand})")

    shared_colors = set(c.lower() for c in lost.attributes.colors) & set(
        c.lower() for c in found.attributes.colors
    )
    if shared_colors:
        reasons.append(f"matching color ({', '.join(sorted(shared_colors))})")
    elif attr_score >= 0.5:
        reasons.append("strong attribute overlap")

    reasons.append(f"found {distance_km:.1f} km away")

    if gap_hours >= 0:
        if gap_hours < 1.0:
            reasons.append(f"{int(round(gap_hours * 60))} minutes later")
        elif gap_hours < 48.0:
            reasons.append(f"{gap_hours:.1f} hours later")
        else:
            reasons.append(f"{gap_hours / 24.0:.1f} days later")
    else:
        reasons.append("reported around the same time")

    sentence = ", ".join(reasons) + "."
    return sentence[0].upper() + sentence[1:] if sentence else "."


def compute_match_score(
    lost: ItemInternal,
    found: ItemInternal,
    weights: MatchWeights,
    max_window_hours: int = 720,
    half_life_km: float = 5.0,
) -> ScoreBreakdown:
    """Compute weighted multi-signal match score between a lost and a found item."""
    emb_sim = cosine_similarity(lost.embedding or [], found.embedding or [])
    attr_sim = structured_attribute_overlap(lost.attributes, found.attributes)
    img_sim = image_attribute_agreement(lost.attributes, found.attributes)
    dist_km = haversine_km(
        lost.location.lat,
        lost.location.lng,
        found.location.lat,
        found.location.lng,
    )
    dist_sim = distance_proximity_score(dist_km, half_life_km=half_life_km)
    time_sim, gap_hours = time_proximity_score(
        lost.timestamp,
        found.timestamp,
        max_window_hours=max_window_hours,
    )

    weight_sum = (
        weights.embedding
        + weights.attributes
        + weights.image_attributes
        + weights.time
        + weights.distance
    )
    if weight_sum <= 0.0:
        total = 0.0
    else:
        raw_total = (
            weights.embedding * emb_sim
            + weights.attributes * attr_sim
            + weights.image_attributes * img_sim
            + weights.time * time_sim
            + weights.distance * dist_sim
        )
        total = max(0.0, min(1.0, raw_total / weight_sum))

    # Hard temporal guard: if found >2h before lost, drastically suppress score
    if time_sim == 0.0:
        total = min(total, 0.20)

    explanation = build_match_explanation(lost, found, attr_sim, dist_km, gap_hours)
    return ScoreBreakdown(
        embedding_similarity=round(emb_sim, 4),
        attribute_overlap=round(attr_sim, 4),
        image_attribute_agreement=round(img_sim, 4),
        time_proximity=round(time_sim, 4),
        distance_proximity=round(dist_sim, 4),
        distance_km=round(dist_km, 2),
        time_gap_hours=round(gap_hours, 2),
        total_score=round(total, 4),
        explanation=explanation,
    )
