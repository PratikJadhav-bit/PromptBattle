"""MatcherAgent: pre-filters opposite-type candidates and scores multi-modal similarity."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import timedelta

from app.agents.base import BaseAgent
from app.config import Settings
from app.models.enums import ReportType, WorkflowState
from app.models.schemas import ItemInternal, MatchRecord, utc_now
from app.services.gemini_client import GeminiAIClient
from app.services.repository import Repository
from app.services.scoring import compute_match_score


@dataclass(frozen=True)
class MatcherInput:
    """Typed input for MatcherAgent."""

    item: ItemInternal


@dataclass(frozen=True)
class MatcherOutput:
    """Typed output produced by MatcherAgent."""

    matches: list[MatchRecord]
    candidates_evaluated: int


class MatcherAgent(BaseAgent[MatcherInput, MatcherOutput]):
    """Finds and ranks candidate matches above configured similarity threshold."""

    name = "MatcherAgent"

    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        ai_client: GeminiAIClient,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._repo = repository
        self._ai = ai_client

    async def _ensure_embedding(self, item: ItemInternal) -> ItemInternal:
        if item.embedding:
            return item
        semantic_text = " ".join(
            part
            for part in [
                item.title,
                item.description,
                item.attributes.category.value.replace("_", " "),
                item.attributes.brand or "",
                " ".join(item.attributes.colors),
                item.attributes.material or "",
            ]
            if part
        )
        emb_hash = hashlib.sha256(semantic_text.lower().encode("utf-8")).hexdigest()
        item.embedding = await self._ai.embed_text(semantic_text, content_hash=emb_hash)
        return item

    async def run(self, data: MatcherInput) -> MatcherOutput:
        """Pre-filter opposite-type items by time window, score candidates, and rank."""
        source = await self._ensure_embedding(data.item)
        opposite_type = (
            ReportType.FOUND if source.report_type == ReportType.LOST else ReportType.LOST
        )

        window = timedelta(hours=self._settings.match_time_window_hours)
        if source.report_type == ReportType.LOST:
            min_ts = source.timestamp - timedelta(hours=2)
            max_ts = source.timestamp + window
        else:
            min_ts = source.timestamp - window
            max_ts = source.timestamp + timedelta(hours=2)

        # Pre-filter by type and time window BEFORE any model/embedding calls
        candidates = await self._repo.list_candidate_items(
            opposite_type=opposite_type,
            min_timestamp=min_ts,
            max_timestamp=max_ts,
            limit=100,
        )

        scored_matches: list[MatchRecord] = []
        for candidate in candidates:
            cand = await self._ensure_embedding(candidate)
            lost_item = source if source.report_type == ReportType.LOST else cand
            found_item = cand if source.report_type == ReportType.LOST else source

            breakdown = compute_match_score(
                lost=lost_item,
                found=found_item,
                weights=self._settings.match_weights,
                max_window_hours=self._settings.match_time_window_hours,
                half_life_km=self._settings.match_half_life_km,
            )

            if breakdown.total_score >= self._settings.match_threshold:
                now = utc_now()
                match = MatchRecord(
                    id=f"m_{uuid.uuid4().hex[:10]}",
                    lost_item_id=lost_item.id,
                    found_item_id=found_item.id,
                    score_breakdown=breakdown,
                    status=WorkflowState.CANDIDATES_FOUND,
                    explanation=breakdown.explanation,
                    created_at=now,
                    updated_at=now,
                )
                scored_matches.append(match)

        scored_matches.sort(key=lambda m: m.score_breakdown.total_score, reverse=True)
        self.logger.info(
            "MatcherAgent evaluated %d candidates for item %s; %d exceeded threshold %.2f",
            len(candidates),
            source.id,
            len(scored_matches),
            self._settings.match_threshold,
        )
        return MatcherOutput(matches=scored_matches, candidates_evaluated=len(candidates))
