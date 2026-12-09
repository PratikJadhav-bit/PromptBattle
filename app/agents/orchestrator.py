"""AgentOrchestrator: explicit persisted state machine driving the autonomous recovery flow."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from app.agents.intake_agent import IntakeAgent, IntakeInput
from app.agents.matcher_agent import MatcherAgent, MatcherInput
from app.agents.notifier_agent import NotifierAgent, NotifyMatchInput
from app.agents.verifier_agent import VerifierAgent, VerifierEvalInput, VerifierPrepareInput
from app.config import Settings
from app.models.enums import (
    VALID_STATE_TRANSITIONS,
    NotificationType,
    ReportType,
    WorkflowState,
)
from app.models.schemas import (
    AuditEvent,
    DemoSeedResponse,
    HandoverRecord,
    HandoverScheduleRequest,
    ItemCreate,
    ItemInternal,
    LocationSchema,
    MatchRecord,
    VerificationChallengeInternal,
    VerificationResult,
    VerificationSubmission,
    utc_now,
)
from app.services.email_provider import EmailProvider
from app.services.gemini_client import GeminiAIClient
from app.services.repository import Repository
from app.services.storage import ImageStorage

logger = logging.getLogger(__name__)


class InvalidTransitionError(ValueError):
    """Raised when an invalid state-machine transition is attempted."""


class AgentOrchestrator:
    """Coordinates Intake, Matcher, Verifier, and Notifier agents via an audited state machine."""

    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        storage: ImageStorage,
        ai_client: GeminiAIClient,
        email_provider: EmailProvider,
    ) -> None:
        self.settings = settings
        self.repo = repository
        self.storage = storage
        self.ai_client = ai_client
        self.email_provider = email_provider

        self.intake_agent = IntakeAgent(settings=settings, ai_client=ai_client, storage=storage)
        self.matcher_agent = MatcherAgent(
            settings=settings, repository=repository, ai_client=ai_client
        )
        self.verifier_agent = VerifierAgent(settings=settings, ai_client=ai_client)
        self.notifier_agent = NotifierAgent(repository=repository, email_provider=email_provider)

    async def _record_audit(
        self,
        entity_type: str,
        entity_id: str,
        from_state: WorkflowState | None,
        to_state: WorkflowState,
        agent_name: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event = AuditEvent(
            id=f"aud_{uuid.uuid4().hex[:10]}",
            entity_type=entity_type,
            entity_id=entity_id,
            from_state=from_state,
            to_state=to_state,
            agent_name=agent_name,
            summary=summary,
            metadata=metadata or {},
            timestamp=utc_now(),
        )
        await self.repo.append_audit(event)
        logger.info(
            "[%s] %s %s: %s -> %s (%s)",
            agent_name,
            entity_type,
            entity_id,
            from_state.value if from_state else "NONE",
            to_state.value,
            summary,
        )

    def _validate_transition(self, current: WorkflowState, target: WorkflowState) -> None:
        allowed = VALID_STATE_TRANSITIONS.get(current, set())
        if target not in allowed:
            raise InvalidTransitionError(
                f"Invalid workflow transition: {current.value} -> {target.value}"
            )

    async def _transition_match(
        self,
        match: MatchRecord,
        target_state: WorkflowState,
        agent_name: str,
        summary: str,
        metadata: dict[str, Any] | None = None,
    ) -> MatchRecord:
        self._validate_transition(match.status, target_state)
        previous = match.status
        match.status = target_state
        match.updated_at = utc_now()
        await self.repo.save_match(match)
        await self._record_audit(
            entity_type="match",
            entity_id=match.id,
            from_state=previous,
            to_state=target_state,
            agent_name=agent_name,
            summary=summary,
            metadata=metadata,
        )
        return match

    async def submit_report(
        self,
        report: ItemCreate,
        image_bytes: bytes | None = None,
        extra_verification_facts: list[str] | None = None,
    ) -> ItemInternal:
        """Run IntakeAgent synchronously, persist the item, and record REPORTED state."""
        intake_out = await self.intake_agent.run(
            IntakeInput(
                report=report,
                image_bytes=image_bytes,
                extra_verification_facts=extra_verification_facts,
            )
        )
        item = intake_out.item
        await self.repo.save_item(item)
        await self._record_audit(
            entity_type="item",
            entity_id=item.id,
            from_state=None,
            to_state=WorkflowState.REPORTED,
            agent_name="IntakeAgent",
            summary=f"Accepted {item.report_type.value} report '{item.title}'",
            metadata={
                "category": item.attributes.category.value,
                "used_fallback": intake_out.used_fallback,
                "from_cache": intake_out.from_cache,
            },
        )
        return item

    async def run_autonomous_pipeline(self, item_id: str) -> list[MatchRecord]:
        """Background workflow: match candidates, prepare verification challenges, and notify."""
        item = await self.repo.get_item(item_id)
        if item is None:
            return []

        matcher_out = await self.matcher_agent.run(MatcherInput(item=item))
        if not matcher_out.matches:
            await self._record_audit(
                entity_type="item",
                entity_id=item.id,
                from_state=item.workflow_state,
                to_state=WorkflowState.REPORTED,
                agent_name="MatcherAgent",
                summary=(
                    f"Evaluated {matcher_out.candidates_evaluated} candidates; "
                    "no matches exceeded threshold."
                ),
            )
            return []

        # Batch fetch related opposite-side items (no N+1 reads)
        related_ids = [
            m.found_item_id if item.report_type == ReportType.LOST else m.lost_item_id
            for m in matcher_out.matches
        ]
        related_map = await self.repo.get_items_by_ids(related_ids)

        # Avoid duplicating matches for the same (lost_item_id, found_item_id) pair
        existing_matches = await self.repo.list_matches_for_item(item.id)
        existing_pairs = {(m.lost_item_id, m.found_item_id) for m in existing_matches}

        created_matches: list[MatchRecord] = []
        for match in matcher_out.matches:
            if (match.lost_item_id, match.found_item_id) in existing_pairs:
                continue

            lost_item = (
                item if item.report_type == ReportType.LOST else related_map.get(match.lost_item_id)
            )
            found_item = (
                item
                if item.report_type == ReportType.FOUND
                else related_map.get(match.found_item_id)
            )
            if lost_item is None or found_item is None:
                continue

            await self.repo.save_match(match)
            await self._record_audit(
                entity_type="match",
                entity_id=match.id,
                from_state=WorkflowState.REPORTED,
                to_state=WorkflowState.CANDIDATES_FOUND,
                agent_name="MatcherAgent",
                summary=f"Candidate match scored {match.score_breakdown.total_score:.2f}",
                metadata={"score": match.score_breakdown.total_score},
            )

            challenge = await self.verifier_agent.prepare_challenge(
                VerifierPrepareInput(match=match, found_item=found_item)
            )
            await self.repo.save_challenge(challenge)
            await self._transition_match(
                match=match,
                target_state=WorkflowState.VERIFICATION_PENDING,
                agent_name="VerifierAgent",
                summary="Generated 3 non-leaking ownership verification questions.",
            )

            await self.notifier_agent.run(
                NotifyMatchInput(
                    match=match,
                    lost_item=lost_item,
                    found_item=found_item,
                    event_kind=NotificationType.MATCH_FOUND,
                )
            )
            created_matches.append(match)

        if created_matches and item.workflow_state == WorkflowState.REPORTED:
            await self.repo.update_item_state(item.id, WorkflowState.VERIFICATION_PENDING)
            await self._record_audit(
                entity_type="item",
                entity_id=item.id,
                from_state=WorkflowState.REPORTED,
                to_state=WorkflowState.VERIFICATION_PENDING,
                agent_name="AgentOrchestrator",
                summary=f"Autonomous pipeline created {len(created_matches)} candidate match(es).",
            )

        return created_matches

    async def get_or_prepare_challenge(
        self, match_id: str
    ) -> VerificationChallengeInternal | None:
        """Return existing verification challenge or generate one if needed."""
        challenge = await self.repo.get_challenge(match_id)
        if challenge is not None:
            return challenge
        match = await self.repo.get_match(match_id)
        if match is None:
            return None
        found_item = await self.repo.get_item(match.found_item_id)
        if found_item is None:
            return None
        challenge = await self.verifier_agent.prepare_challenge(
            VerifierPrepareInput(match=match, found_item=found_item)
        )
        await self.repo.save_challenge(challenge)
        return challenge

    async def verify_claim(
        self, match_id: str, submission: VerificationSubmission
    ) -> VerificationResult:
        """Evaluate ownership verification answers and advance state machine if passed."""
        match = await self.repo.get_match(match_id)
        if match is None:
            raise KeyError(f"Match {match_id} not found.")

        challenge = await self.get_or_prepare_challenge(match_id)
        if challenge is None:
            raise KeyError(f"Verification challenge for {match_id} not found.")

        items_map = await self.repo.get_items_by_ids([match.lost_item_id, match.found_item_id])
        lost_item = items_map.get(match.lost_item_id)
        found_item = items_map.get(match.found_item_id)
        if lost_item is None or found_item is None:
            raise KeyError("Associated lost or found item not found.")

        eval_out = await self.verifier_agent.run(
            VerifierEvalInput(
                challenge=challenge,
                found_item=found_item,
                lost_item=lost_item,
                submission=submission,
            )
        )
        await self.repo.save_challenge(eval_out.updated_challenge)

        if eval_out.result.passed and match.status == WorkflowState.VERIFICATION_PENDING:
            await self._transition_match(
                match=match,
                target_state=WorkflowState.VERIFIED,
                agent_name="VerifierAgent",
                summary=f"Ownership verified (confidence={eval_out.result.confidence:.2f}).",
                metadata={"confidence": eval_out.result.confidence},
            )
            await self.notifier_agent.run(
                NotifyMatchInput(
                    match=match,
                    lost_item=lost_item,
                    found_item=found_item,
                    event_kind=NotificationType.VERIFICATION_PASSED,
                )
            )
            await self._transition_match(
                match=match,
                target_state=WorkflowState.NOTIFIED,
                agent_name="NotifierAgent",
                summary="Both parties notified with unlocked contacts and safe handover options.",
            )
            await self.repo.update_item_state(lost_item.id, WorkflowState.NOTIFIED)
            await self.repo.update_item_state(found_item.id, WorkflowState.NOTIFIED)

        elif eval_out.result.locked_out and match.status == WorkflowState.VERIFICATION_PENDING:
            await self._transition_match(
                match=match,
                target_state=WorkflowState.REJECTED,
                agent_name="VerifierAgent",
                summary="Verification failed and locked after maximum attempts.",
            )
            await self.notifier_agent.run(
                NotifyMatchInput(
                    match=match,
                    lost_item=lost_item,
                    found_item=found_item,
                    event_kind=NotificationType.VERIFICATION_FAILED,
                )
            )
        else:
            await self._record_audit(
                entity_type="match",
                entity_id=match.id,
                from_state=match.status,
                to_state=match.status,
                agent_name="VerifierAgent",
                summary=(
                    f"Verification attempt recorded; "
                    f"{eval_out.result.attempts_remaining} attempt(s) remaining."
                ),
            )

        return eval_out.result

    async def schedule_handover(
        self, match_id: str, req: HandoverScheduleRequest
    ) -> HandoverRecord:
        """Confirm agreed safe handover location & time slot."""
        match = await self.repo.get_match(match_id)
        if match is None:
            raise KeyError(f"Match {match_id} not found.")
        if match.status != WorkflowState.NOTIFIED:
            raise InvalidTransitionError(
                "Handover can only be scheduled from NOTIFIED state "
                f"(current: {match.status.value})."
            )
        items_map = await self.repo.get_items_by_ids([match.lost_item_id, match.found_item_id])
        lost_item = items_map[match.lost_item_id]
        found_item = items_map[match.found_item_id]
        existing = await self.repo.get_handover(match_id)

        handover = await self.notifier_agent.schedule_handover(
            match=match,
            lost_item=lost_item,
            found_item=found_item,
            req=req,
            existing_handover=existing,
        )
        await self._transition_match(
            match=match,
            target_state=WorkflowState.HANDOVER_SCHEDULED,
            agent_name="NotifierAgent",
            summary=f"Handover scheduled at {req.agreed_location} ({req.agreed_slot}).",
        )
        await self.repo.update_item_state(lost_item.id, WorkflowState.HANDOVER_SCHEDULED)
        await self.repo.update_item_state(found_item.id, WorkflowState.HANDOVER_SCHEDULED)
        return handover

    async def mark_recovered(self, match_id: str) -> HandoverRecord:
        """Complete recovery workflow and transition match + items to RECOVERED."""
        match = await self.repo.get_match(match_id)
        if match is None:
            raise KeyError(f"Match {match_id} not found.")
        if match.status != WorkflowState.HANDOVER_SCHEDULED:
            raise InvalidTransitionError(
                "Item can only be marked RECOVERED from HANDOVER_SCHEDULED "
                f"(current: {match.status.value})."
            )
        items_map = await self.repo.get_items_by_ids([match.lost_item_id, match.found_item_id])
        lost_item = items_map[match.lost_item_id]
        found_item = items_map[match.found_item_id]
        handover = await self.repo.get_handover(match_id)
        if handover is None:
            raise KeyError(f"Handover record for {match_id} not found.")

        updated = await self.notifier_agent.mark_recovered(
            match=match,
            lost_item=lost_item,
            found_item=found_item,
            handover=handover,
        )
        await self._transition_match(
            match=match,
            target_state=WorkflowState.RECOVERED,
            agent_name="NotifierAgent",
            summary="Item handover confirmed and marked RECOVERED.",
        )
        await self.repo.update_item_state(lost_item.id, WorkflowState.RECOVERED)
        await self.repo.update_item_state(found_item.id, WorkflowState.RECOVERED)
        return updated

    async def seed_demo_data(self, reset: bool = False) -> DemoSeedResponse:
        """Seed realistic lost and found items and trigger autonomous matching immediately."""
        if reset:
            await self.repo.clear_all()

        existing = await self.repo.list_items(limit=5)
        if existing and not reset:
            matches = await self.repo.list_all_matches(limit=50)
            return DemoSeedResponse(
                seeded_items=0,
                matches_created=len(matches),
                message="Demo data is already loaded.",
            )

        now = datetime.now(UTC)
        samples: list[tuple[ItemCreate, list[str] | None]] = [
            (
                ItemCreate(
                    report_type=ReportType.FOUND,
                    title="Black Sony WH-1000XM5 Wireless Headphones",
                    description=(
                        "Found black Sony over-ear noise-cancelling headphones inside a dark "
                        "fabric carrying case on a bench near the Central Library Fountain. "
                        "Noticeable small scuff on the left earcup and a tiny mountain sticker "
                        "inside the zipper pouch."
                    ),
                    timestamp=now - timedelta(hours=3),
                    location=LocationSchema(
                        lat=37.7793, lng=-122.4192, label="Civic Center Plaza Library Fountain"
                    ),
                    contact_email="finder.maya@example.com",
                    contact_name="Maya Lin",
                ),
                [
                    "Tiny blue mountain sticker tucked inside the inner zipper mesh pouch",
                    "Small scuff mark on the outer left earcup housing",
                    "Includes a short USB-C charging cable and 3.5mm audio cord in the case",
                ],
            ),
            (
                ItemCreate(
                    report_type=ReportType.LOST,
                    title="Sony WH-1000XM5 Black Headphones in Case",
                    description=(
                        "Lost my black Sony WH-1000XM5 wireless headphones in their dark fabric "
                        "case while walking past City Hall and Civic Center Library around noon. "
                        "Has a small scuff on the left earcup."
                    ),
                    timestamp=now - timedelta(hours=6),
                    location=LocationSchema(
                        lat=37.7785, lng=-122.4178, label="Civic Center Plaza West Walkway"
                    ),
                    contact_email="alex.rivera@example.com",
                    contact_name="Alex Rivera",
                ),
                None,
            ),
            (
                ItemCreate(
                    report_type=ReportType.FOUND,
                    title="Navy Patagonia Refugio Backpack 26L",
                    description=(
                        "Found a navy blue Patagonia backpack left at BART Embarcadero concourse "
                        "seating. Has a brass compass keychain clipped to the front loop and a "
                        "stainless steel water bottle in the side pocket."
                    ),
                    timestamp=now - timedelta(hours=10),
                    location=LocationSchema(
                        lat=37.7929, lng=-122.3970, label="Embarcadero Station Concourse"
                    ),
                    contact_email="station.sam@example.com",
                    contact_name="Samira Patel",
                ),
                [
                    "Brass compass keychain attached to the front daisy-chain loop",
                    "Hardcover sci-fi novel and a silver Hydro Flask inside",
                    "Luggage tag inside front pocket has initials J.K.",
                ],
            ),
            (
                ItemCreate(
                    report_type=ReportType.LOST,
                    title="Patagonia Navy Blue Backpack",
                    description=(
                        "Misplaced my navy blue Patagonia backpack near Embarcadero transit "
                        "station this morning. Had a brass compass keychain and my Hydro Flask "
                        "bottle."
                    ),
                    timestamp=now - timedelta(hours=12),
                    location=LocationSchema(
                        lat=37.7936, lng=-122.3965, label="Embarcadero Ferry Plaza"
                    ),
                    contact_email="jordan.kim@example.com",
                    contact_name="Jordan Kim",
                ),
                None,
            ),
            (
                ItemCreate(
                    report_type=ReportType.FOUND,
                    title="Brown Bellroy Leather Cardholder Wallet",
                    description=(
                        "Found a slim brown Bellroy leather wallet on a cafe patio table near "
                        "Dolores Park. Contains transit pass and a stamped coffee loyalty card."
                    ),
                    timestamp=now - timedelta(hours=18),
                    location=LocationSchema(
                        lat=37.7596, lng=-122.4269, label="Dolores Park North Corner"
                    ),
                    contact_email="cafe.helper@example.com",
                    contact_name="Devon Brooks",
                ),
                [
                    "Contains a green Clipper transit card and 4-stamp cafe loyalty card",
                    "Gold foil embossed owl logo on the inner leather flap",
                    "One folded 5 dollar bill in the hidden center sleeve",
                ],
            ),
        ]

        created_items: list[ItemInternal] = []
        for report, facts in samples:
            item = await self.submit_report(report=report, extra_verification_facts=facts)
            created_items.append(item)

        total_matches = 0
        for item in created_items:
            matches = await self.run_autonomous_pipeline(item.id)
            total_matches += len(matches)

        return DemoSeedResponse(
            seeded_items=len(created_items),
            matches_created=total_matches,
            message=(
                f"Seeded {len(created_items)} realistic reports and autonomously created "
                f"{total_matches} high-confidence match(es)."
            ),
        )
