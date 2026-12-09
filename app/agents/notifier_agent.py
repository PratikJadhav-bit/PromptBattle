"""NotifierAgent: masked notifications, safe handover proposals, and recovery completion."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from app.agents.base import BaseAgent
from app.models.enums import NotificationType, WorkflowState
from app.models.schemas import (
    HandoverRecord,
    HandoverScheduleRequest,
    ItemInternal,
    MatchRecord,
    NotificationRecord,
    utc_now,
)
from app.services.email_provider import EmailProvider
from app.services.repository import Repository


@dataclass(frozen=True)
class NotifyMatchInput:
    """Input for NotifierAgent."""

    match: MatchRecord
    lost_item: ItemInternal
    found_item: ItemInternal
    event_kind: NotificationType


@dataclass(frozen=True)
class NotifyMatchOutput:
    """Output produced by NotifierAgent."""

    notifications: list[NotificationRecord]
    handover: HandoverRecord | None = None


def _build_safe_handover_suggestions(
    lost_label: str, found_label: str
) -> tuple[list[str], list[str]]:
    """Suggest safe, well-lit public handover locations and upcoming time slots."""
    area_hint = found_label or lost_label
    locations = [
        f"Public Library Main Lobby (near {area_hint})",
        f"Police Precinct Safe Exchange Zone (nearest to {area_hint})",
        f"Community Center / Transit Information Desk ({area_hint})",
    ]
    slots = [
        "Tomorrow, 10:00 AM - 11:00 AM",
        "Tomorrow, 2:00 PM - 3:00 PM",
        "Tomorrow, 5:30 PM - 6:30 PM",
        "This Saturday, 11:00 AM - 12:30 PM",
    ]
    return locations, slots


class NotifierAgent(BaseAgent[NotifyMatchInput, NotifyMatchOutput]):
    """Notifies matched parties (masking contacts until verified) and coordinates safe handover."""

    name = "NotifierAgent"

    def __init__(self, repository: Repository, email_provider: EmailProvider) -> None:
        super().__init__()
        self._repo = repository
        self._email = email_provider

    async def run(self, data: NotifyMatchInput) -> NotifyMatchOutput:
        """Dispatch in-app + stubbed email notifications based on workflow event kind."""
        lost_pub = data.lost_item.to_public()
        found_pub = data.found_item.to_public()
        created: list[NotificationRecord] = []
        handover: HandoverRecord | None = None

        if data.event_kind == NotificationType.MATCH_FOUND:
            notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=data.lost_item.id,
                recipient_masked=lost_pub.masked_contact,
                match_id=data.match.id,
                notification_type=NotificationType.MATCH_FOUND,
                title=f"Potential match found for '{data.lost_item.title}'",
                message=(
                    f"A found item ('{data.found_item.title}') scored "
                    f"{int(round(data.match.score_breakdown.total_score * 100))}% similarity. "
                    f"Complete ownership verification to connect with {found_pub.masked_contact}."
                ),
            )
            await self._repo.save_notification(notif)
            await self._email.send_email(
                recipient_email=data.lost_item.contact_email,
                recipient_masked=lost_pub.masked_contact,
                subject=notif.title,
                body=notif.message,
            )
            created.append(notif)

        elif data.event_kind == NotificationType.VERIFICATION_PASSED:
            locations, slots = _build_safe_handover_suggestions(
                data.lost_item.location.label,
                data.found_item.location.label,
            )
            handover = HandoverRecord(
                match_id=data.match.id,
                suggested_locations=locations,
                suggested_slots=slots,
                status=WorkflowState.NOTIFIED,
            )
            await self._repo.save_handover(handover)

            owner_notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=data.lost_item.id,
                recipient_masked=lost_pub.masked_contact,
                match_id=data.match.id,
                notification_type=NotificationType.HANDOVER_PROPOSED,
                title=f"Ownership verified for '{data.found_item.title}'",
                message=(
                    f"Verification passed! Finder contact unlocked: "
                    f"{data.found_item.contact_name} ({data.found_item.contact_email}). "
                    "Please choose a safe public handover location and time slot."
                ),
            )
            finder_notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=data.found_item.id,
                recipient_masked=found_pub.masked_contact,
                match_id=data.match.id,
                notification_type=NotificationType.VERIFICATION_PASSED,
                title=f"Verified owner found for '{data.found_item.title}'",
                message=(
                    f"The owner passed AI ownership verification! Verified owner contact: "
                    f"{data.lost_item.contact_name} ({data.lost_item.contact_email}). "
                    "Public handover proposals are ready."
                ),
            )
            for n, raw_email, masked in (
                (owner_notif, data.lost_item.contact_email, lost_pub.masked_contact),
                (finder_notif, data.found_item.contact_email, found_pub.masked_contact),
            ):
                await self._repo.save_notification(n)
                await self._email.send_email(
                    recipient_email=raw_email,
                    recipient_masked=masked,
                    subject=n.title,
                    body=n.message,
                )
                created.append(n)

        elif data.event_kind == NotificationType.VERIFICATION_FAILED:
            notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=data.lost_item.id,
                recipient_masked=lost_pub.masked_contact,
                match_id=data.match.id,
                notification_type=NotificationType.VERIFICATION_FAILED,
                title=f"Verification locked for match {data.match.id}",
                message=(
                    "Maximum verification attempts were exceeded. Contact details remain protected."
                ),
            )
            await self._repo.save_notification(notif)
            created.append(notif)

        self.logger.info(
            "NotifierAgent processed %s for match %s (%d notifications)",
            data.event_kind.value,
            data.match.id,
            len(created),
        )
        return NotifyMatchOutput(notifications=created, handover=handover)

    async def schedule_handover(
        self,
        match: MatchRecord,
        lost_item: ItemInternal,
        found_item: ItemInternal,
        req: HandoverScheduleRequest,
        existing_handover: HandoverRecord | None,
    ) -> HandoverRecord:
        """Record agreed public handover location & time slot and notify both parties."""
        locations, slots = _build_safe_handover_suggestions(
            lost_item.location.label,
            found_item.location.label,
        )
        handover = existing_handover or HandoverRecord(
            match_id=match.id,
            suggested_locations=locations,
            suggested_slots=slots,
        )
        handover.agreed_location = req.agreed_location
        handover.agreed_slot = req.agreed_slot
        handover.status = WorkflowState.HANDOVER_SCHEDULED
        handover.updated_at = utc_now()
        await self._repo.save_handover(handover)

        for item in (lost_item, found_item):
            pub = item.to_public()
            notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=item.id,
                recipient_masked=pub.masked_contact,
                match_id=match.id,
                notification_type=NotificationType.HANDOVER_SCHEDULED,
                title=f"Handover scheduled for '{found_item.title}'",
                message=f"Agreed public meetup: {req.agreed_location} at {req.agreed_slot}.",
            )
            await self._repo.save_notification(notif)
            await self._email.send_email(
                recipient_email=item.contact_email,
                recipient_masked=pub.masked_contact,
                subject=notif.title,
                body=notif.message,
            )

        return handover

    async def mark_recovered(
        self,
        match: MatchRecord,
        lost_item: ItemInternal,
        found_item: ItemInternal,
        handover: HandoverRecord,
    ) -> HandoverRecord:
        """Mark the handover and item recovery complete."""
        now = utc_now()
        handover.status = WorkflowState.RECOVERED
        handover.recovered_at = now
        handover.updated_at = now
        await self._repo.save_handover(handover)

        for item in (lost_item, found_item):
            pub = item.to_public()
            notif = NotificationRecord(
                id=f"n_{uuid.uuid4().hex[:10]}",
                recipient_item_id=item.id,
                recipient_masked=pub.masked_contact,
                match_id=match.id,
                notification_type=NotificationType.ITEM_RECOVERED,
                title=f"Item recovered: '{found_item.title}'",
                message="Recovery confirmed! Thank you for using FindIt Detective.",
            )
            await self._repo.save_notification(notif)

        return handover
