"""Domain enumerations and state-machine definitions."""

from enum import StrEnum


class ReportType(StrEnum):
    """Whether an item report is for a lost or found item."""

    LOST = "lost"
    FOUND = "found"


class WorkflowState(StrEnum):
    """Explicit persisted states for the agentic item recovery state machine."""

    REPORTED = "REPORTED"
    CANDIDATES_FOUND = "CANDIDATES_FOUND"
    VERIFICATION_PENDING = "VERIFICATION_PENDING"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    NOTIFIED = "NOTIFIED"
    HANDOVER_SCHEDULED = "HANDOVER_SCHEDULED"
    RECOVERED = "RECOVERED"


VALID_STATE_TRANSITIONS: dict[WorkflowState, set[WorkflowState]] = {
    WorkflowState.REPORTED: {
        WorkflowState.CANDIDATES_FOUND,
        WorkflowState.REPORTED,
    },
    WorkflowState.CANDIDATES_FOUND: {
        WorkflowState.VERIFICATION_PENDING,
        WorkflowState.REJECTED,
    },
    WorkflowState.VERIFICATION_PENDING: {
        WorkflowState.VERIFIED,
        WorkflowState.REJECTED,
        WorkflowState.VERIFICATION_PENDING,
    },
    WorkflowState.VERIFIED: {
        WorkflowState.NOTIFIED,
    },
    WorkflowState.NOTIFIED: {
        WorkflowState.HANDOVER_SCHEDULED,
    },
    WorkflowState.HANDOVER_SCHEDULED: {
        WorkflowState.RECOVERED,
    },
    WorkflowState.REJECTED: set(),
    WorkflowState.RECOVERED: set(),
}


class ItemCategory(StrEnum):
    """Normalized item categories extracted by IntakeAgent."""

    ELECTRONICS = "electronics"
    WALLET_BAG = "wallet_bag"
    KEYS = "keys"
    JEWELRY_WATCH = "jewelry_watch"
    CLOTHING = "clothing"
    DOCUMENTS = "documents"
    ACCESSORIES = "accessories"
    PET_COLLAR = "pet_collar"
    OTHER = "other"


class NotificationType(StrEnum):
    """Types of in-app and email notifications."""

    MATCH_FOUND = "match_found"
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_FAILED = "verification_failed"
    HANDOVER_PROPOSED = "handover_proposed"
    HANDOVER_SCHEDULED = "handover_scheduled"
    ITEM_RECOVERED = "item_recovered"
