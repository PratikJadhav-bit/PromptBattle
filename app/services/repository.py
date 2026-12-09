"""Persistence layer interface with InMemoryRepository and Cloud Firestore implementations."""

from __future__ import annotations

import asyncio
import logging
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any, cast

from app.config import Settings
from app.models.enums import ReportType, WorkflowState
from app.models.schemas import (
    AuditEvent,
    HandoverRecord,
    ItemInternal,
    MatchRecord,
    NotificationRecord,
    VerificationChallengeInternal,
    utc_now,
)

logger = logging.getLogger(__name__)


class Repository(ABC):
    """Repository abstraction over Firestore (native mode) and InMemory dev/test store."""

    @abstractmethod
    async def save_item(self, item: ItemInternal) -> None:
        """Create or update an item record."""

    @abstractmethod
    async def get_item(self, item_id: str) -> ItemInternal | None:
        """Retrieve a single item by ID."""

    @abstractmethod
    async def get_items_by_ids(self, item_ids: list[str]) -> dict[str, ItemInternal]:
        """Batch-fetch multiple items in one operation to avoid N+1 reads."""

    @abstractmethod
    async def list_items(
        self,
        report_type: ReportType | None = None,
        query: str | None = None,
        limit: int = 50,
    ) -> list[ItemInternal]:
        """List items ordered newest-first with optional type and text filtering."""

    @abstractmethod
    async def list_candidate_items(
        self,
        opposite_type: ReportType,
        min_timestamp: datetime,
        max_timestamp: datetime,
        limit: int = 100,
    ) -> list[ItemInternal]:
        """Pre-filter candidate items by opposite type and timestamp window."""

    @abstractmethod
    async def update_item_state(self, item_id: str, new_state: WorkflowState) -> None:
        """Update item workflow_state."""

    @abstractmethod
    async def save_match(self, match: MatchRecord) -> None:
        """Persist or update a match record."""

    @abstractmethod
    async def get_match(self, match_id: str) -> MatchRecord | None:
        """Retrieve a match record by ID."""

    @abstractmethod
    async def list_matches_for_item(self, item_id: str) -> list[MatchRecord]:
        """List matches involving the given item ID, sorted by score descending."""

    @abstractmethod
    async def list_all_matches(self, limit: int = 100) -> list[MatchRecord]:
        """List all matches sorted by score descending."""

    @abstractmethod
    async def update_match_state(self, match_id: str, new_state: WorkflowState) -> None:
        """Update match workflow status."""

    @abstractmethod
    async def save_challenge(self, challenge: VerificationChallengeInternal) -> None:
        """Persist or update a verification challenge."""

    @abstractmethod
    async def get_challenge(self, match_id: str) -> VerificationChallengeInternal | None:
        """Retrieve a verification challenge by match ID."""

    @abstractmethod
    async def save_notification(self, notification: NotificationRecord) -> None:
        """Persist a notification record."""

    @abstractmethod
    async def list_notifications(self, limit: int = 100) -> list[NotificationRecord]:
        """List notifications newest-first."""

    @abstractmethod
    async def mark_notification_read(self, notification_id: str) -> bool:
        """Mark a notification as read."""

    @abstractmethod
    async def save_handover(self, handover: HandoverRecord) -> None:
        """Persist or update handover record."""

    @abstractmethod
    async def get_handover(self, match_id: str) -> HandoverRecord | None:
        """Retrieve handover record by match ID."""

    @abstractmethod
    async def append_audit(self, event: AuditEvent) -> None:
        """Append an agent decision or state transition to the audit trail."""

    @abstractmethod
    async def list_audit_events(
        self, entity_id: str | None = None, limit: int = 200
    ) -> list[AuditEvent]:
        """List audit trail events newest-first."""

    @abstractmethod
    async def get_cached_embedding(self, content_hash: str) -> list[float] | None:
        """Retrieve cached embedding vector by content hash."""

    @abstractmethod
    async def set_cached_embedding(self, content_hash: str, embedding: list[float]) -> None:
        """Store embedding vector by content hash."""

    @abstractmethod
    async def get_cached_vision(self, content_hash: str) -> dict[str, Any] | None:
        """Retrieve cached structured attributes/facts analysis by content hash."""

    @abstractmethod
    async def set_cached_vision(self, content_hash: str, payload: dict[str, Any]) -> None:
        """Store structured attributes/facts analysis by content hash."""

    @abstractmethod
    async def clear_all(self) -> None:
        """Reset repository state (used by tests and demo re-seeding)."""


class InMemoryRepository(Repository):
    """Thread-safe in-memory repository for zero-config local dev and pytest."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._items: dict[str, ItemInternal] = {}
        self._matches: dict[str, MatchRecord] = {}
        self._challenges: dict[str, VerificationChallengeInternal] = {}
        self._notifications: dict[str, NotificationRecord] = {}
        self._handovers: dict[str, HandoverRecord] = {}
        self._audits: list[AuditEvent] = []
        self._embedding_cache: dict[str, list[float]] = {}
        self._vision_cache: dict[str, dict[str, Any]] = {}

    async def save_item(self, item: ItemInternal) -> None:
        async with self._lock:
            self._items[item.id] = item.model_copy(deep=True)

    async def get_item(self, item_id: str) -> ItemInternal | None:
        async with self._lock:
            found = self._items.get(item_id)
            return found.model_copy(deep=True) if found else None

    async def get_items_by_ids(self, item_ids: list[str]) -> dict[str, ItemInternal]:
        async with self._lock:
            return {
                iid: self._items[iid].model_copy(deep=True)
                for iid in dict.fromkeys(item_ids)
                if iid in self._items
            }

    async def list_items(
        self,
        report_type: ReportType | None = None,
        query: str | None = None,
        limit: int = 50,
    ) -> list[ItemInternal]:
        async with self._lock:
            items = list(self._items.values())
        if report_type is not None:
            items = [i for i in items if i.report_type == report_type]
        if query and query.strip():
            needle = query.strip().lower()
            items = [
                i
                for i in items
                if needle in i.title.lower()
                or needle in i.description.lower()
                or needle in i.location.label.lower()
                or needle in (i.attributes.brand or "").lower()
                or needle in i.attributes.category.value.lower()
                or any(needle in c.lower() for c in i.attributes.colors)
            ]
        items.sort(key=lambda x: x.created_at, reverse=True)
        return [i.model_copy(deep=True) for i in items[:limit]]

    async def list_candidate_items(
        self,
        opposite_type: ReportType,
        min_timestamp: datetime,
        max_timestamp: datetime,
        limit: int = 100,
    ) -> list[ItemInternal]:
        min_utc = min_timestamp if min_timestamp.tzinfo else min_timestamp.replace(tzinfo=UTC)
        max_utc = max_timestamp if max_timestamp.tzinfo else max_timestamp.replace(tzinfo=UTC)
        async with self._lock:
            candidates = [
                i.model_copy(deep=True)
                for i in self._items.values()
                if i.report_type == opposite_type
                and i.workflow_state != WorkflowState.RECOVERED
                and min_utc <= i.timestamp <= max_utc
            ]
        candidates.sort(key=lambda x: x.timestamp, reverse=True)
        return candidates[:limit]

    async def update_item_state(self, item_id: str, new_state: WorkflowState) -> None:
        async with self._lock:
            item = self._items.get(item_id)
            if item:
                item.workflow_state = new_state
                item.updated_at = utc_now()

    async def save_match(self, match: MatchRecord) -> None:
        async with self._lock:
            self._matches[match.id] = match.model_copy(deep=True)

    async def get_match(self, match_id: str) -> MatchRecord | None:
        async with self._lock:
            match = self._matches.get(match_id)
            return match.model_copy(deep=True) if match else None

    async def list_matches_for_item(self, item_id: str) -> list[MatchRecord]:
        async with self._lock:
            matches = [
                m.model_copy(deep=True)
                for m in self._matches.values()
                if m.lost_item_id == item_id or m.found_item_id == item_id
            ]
        matches.sort(key=lambda m: m.score_breakdown.total_score, reverse=True)
        return matches

    async def list_all_matches(self, limit: int = 100) -> list[MatchRecord]:
        async with self._lock:
            matches = [m.model_copy(deep=True) for m in self._matches.values()]
        matches.sort(key=lambda m: m.score_breakdown.total_score, reverse=True)
        return matches[:limit]

    async def update_match_state(self, match_id: str, new_state: WorkflowState) -> None:
        async with self._lock:
            match = self._matches.get(match_id)
            if match:
                match.status = new_state
                match.updated_at = utc_now()

    async def save_challenge(self, challenge: VerificationChallengeInternal) -> None:
        async with self._lock:
            self._challenges[challenge.match_id] = challenge.model_copy(deep=True)

    async def get_challenge(self, match_id: str) -> VerificationChallengeInternal | None:
        async with self._lock:
            ch = self._challenges.get(match_id)
            return ch.model_copy(deep=True) if ch else None

    async def save_notification(self, notification: NotificationRecord) -> None:
        async with self._lock:
            self._notifications[notification.id] = notification.model_copy(deep=True)

    async def list_notifications(self, limit: int = 100) -> list[NotificationRecord]:
        async with self._lock:
            items = [n.model_copy(deep=True) for n in self._notifications.values()]
        items.sort(key=lambda n: n.created_at, reverse=True)
        return items[:limit]

    async def mark_notification_read(self, notification_id: str) -> bool:
        async with self._lock:
            notif = self._notifications.get(notification_id)
            if not notif:
                return False
            notif.read = True
            return True

    async def save_handover(self, handover: HandoverRecord) -> None:
        async with self._lock:
            self._handovers[handover.match_id] = handover.model_copy(deep=True)

    async def get_handover(self, match_id: str) -> HandoverRecord | None:
        async with self._lock:
            h = self._handovers.get(match_id)
            return h.model_copy(deep=True) if h else None

    async def append_audit(self, event: AuditEvent) -> None:
        async with self._lock:
            self._audits.append(event.model_copy(deep=True))

    async def list_audit_events(
        self, entity_id: str | None = None, limit: int = 200
    ) -> list[AuditEvent]:
        async with self._lock:
            events = [
                e.model_copy(deep=True)
                for e in self._audits
                if entity_id is None or e.entity_id == entity_id
            ]
        events.sort(key=lambda e: e.timestamp, reverse=True)
        return events[:limit]

    async def get_cached_embedding(self, content_hash: str) -> list[float] | None:
        async with self._lock:
            vec = self._embedding_cache.get(content_hash)
            return list(vec) if vec is not None else None

    async def set_cached_embedding(self, content_hash: str, embedding: list[float]) -> None:
        async with self._lock:
            self._embedding_cache[content_hash] = list(embedding)

    async def get_cached_vision(self, content_hash: str) -> dict[str, Any] | None:
        async with self._lock:
            data = self._vision_cache.get(content_hash)
            return dict(data) if data is not None else None

    async def set_cached_vision(self, content_hash: str, payload: dict[str, Any]) -> None:
        async with self._lock:
            self._vision_cache[content_hash] = dict(payload)

    async def clear_all(self) -> None:
        async with self._lock:
            self._items.clear()
            self._matches.clear()
            self._challenges.clear()
            self._notifications.clear()
            self._handovers.clear()
            self._audits.clear()
            self._embedding_cache.clear()
            self._vision_cache.clear()


class FirestoreRepository(Repository):
    """Google Cloud Firestore (native mode) async repository with batched reads."""

    def __init__(self, project_id: str | None = None, database: str = "(default)") -> None:
        from google.cloud import firestore  # type: ignore[attr-defined]

        self._firestore = firestore
        self._client = firestore.AsyncClient(project=project_id, database=database)

    async def save_item(self, item: ItemInternal) -> None:
        await self._client.collection("items").document(item.id).set(item.model_dump(mode="json"))

    async def get_item(self, item_id: str) -> ItemInternal | None:
        snap = await self._client.collection("items").document(item_id).get()
        if not snap.exists:
            return None
        return ItemInternal.model_validate(snap.to_dict())

    async def get_items_by_ids(self, item_ids: list[str]) -> dict[str, ItemInternal]:
        unique_ids = list(dict.fromkeys(item_ids))
        if not unique_ids:
            return {}
        refs = [self._client.collection("items").document(iid) for iid in unique_ids]
        result: dict[str, ItemInternal] = {}
        async for snap in self._client.get_all(refs):
            if snap.exists:
                item = ItemInternal.model_validate(snap.to_dict())
                result[item.id] = item
        return result

    async def list_items(
        self,
        report_type: ReportType | None = None,
        query: str | None = None,
        limit: int = 50,
    ) -> list[ItemInternal]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        field_filter = cast(Any, FieldFilter)
        ref: Any = self._client.collection("items")
        if report_type is not None:
            ref = ref.where(filter=field_filter("report_type", "==", report_type.value))
        ref = ref.order_by("created_at", direction=self._firestore.Query.DESCENDING).limit(limit)
        items: list[ItemInternal] = []
        async for snap in ref.stream():
            items.append(ItemInternal.model_validate(snap.to_dict()))
        if query and query.strip():
            needle = query.strip().lower()
            items = [
                i
                for i in items
                if needle in i.title.lower()
                or needle in i.description.lower()
                or needle in i.location.label.lower()
                or needle in (i.attributes.brand or "").lower()
            ]
        return items

    async def list_candidate_items(
        self,
        opposite_type: ReportType,
        min_timestamp: datetime,
        max_timestamp: datetime,
        limit: int = 100,
    ) -> list[ItemInternal]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        field_filter = cast(Any, FieldFilter)
        ref = (
            self._client.collection("items")
            .where(filter=field_filter("report_type", "==", opposite_type.value))
            .where(filter=field_filter("timestamp", ">=", min_timestamp.isoformat()))
            .where(filter=field_filter("timestamp", "<=", max_timestamp.isoformat()))
            .limit(limit)
        )
        candidates: list[ItemInternal] = []
        async for snap in ref.stream():
            item = ItemInternal.model_validate(snap.to_dict())
            if item.workflow_state != WorkflowState.RECOVERED:
                candidates.append(item)
        return candidates

    async def update_item_state(self, item_id: str, new_state: WorkflowState) -> None:
        await self._client.collection("items").document(item_id).update(
            {"workflow_state": new_state.value, "updated_at": utc_now().isoformat()}
        )

    async def save_match(self, match: MatchRecord) -> None:
        await self._client.collection("matches").document(match.id).set(
            match.model_dump(mode="json")
        )

    async def get_match(self, match_id: str) -> MatchRecord | None:
        snap = await self._client.collection("matches").document(match_id).get()
        if not snap.exists:
            return None
        return MatchRecord.model_validate(snap.to_dict())

    async def list_matches_for_item(self, item_id: str) -> list[MatchRecord]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        field_filter = cast(Any, FieldFilter)
        lost_stream = (
            self._client.collection("matches")
            .where(filter=field_filter("lost_item_id", "==", item_id))
            .stream()
        )
        found_stream = (
            self._client.collection("matches")
            .where(filter=field_filter("found_item_id", "==", item_id))
            .stream()
        )
        matches_by_id: dict[str, MatchRecord] = {}
        async for snap in lost_stream:
            m = MatchRecord.model_validate(snap.to_dict())
            matches_by_id[m.id] = m
        async for snap in found_stream:
            m = MatchRecord.model_validate(snap.to_dict())
            matches_by_id[m.id] = m
        matches = list(matches_by_id.values())
        matches.sort(key=lambda m: m.score_breakdown.total_score, reverse=True)
        return matches

    async def list_all_matches(self, limit: int = 100) -> list[MatchRecord]:
        matches: list[MatchRecord] = []
        async for snap in self._client.collection("matches").limit(limit).stream():
            matches.append(MatchRecord.model_validate(snap.to_dict()))
        matches.sort(key=lambda m: m.score_breakdown.total_score, reverse=True)
        return matches

    async def update_match_state(self, match_id: str, new_state: WorkflowState) -> None:
        await self._client.collection("matches").document(match_id).update(
            {"status": new_state.value, "updated_at": utc_now().isoformat()}
        )

    async def save_challenge(self, challenge: VerificationChallengeInternal) -> None:
        await self._client.collection("challenges").document(challenge.match_id).set(
            challenge.model_dump(mode="json")
        )

    async def get_challenge(self, match_id: str) -> VerificationChallengeInternal | None:
        snap = await self._client.collection("challenges").document(match_id).get()
        if not snap.exists:
            return None
        return VerificationChallengeInternal.model_validate(snap.to_dict())

    async def save_notification(self, notification: NotificationRecord) -> None:
        await self._client.collection("notifications").document(notification.id).set(
            notification.model_dump(mode="json")
        )

    async def list_notifications(self, limit: int = 100) -> list[NotificationRecord]:
        ref = (
            self._client.collection("notifications")
            .order_by("created_at", direction=self._firestore.Query.DESCENDING)
            .limit(limit)
        )
        items: list[NotificationRecord] = []
        async for snap in ref.stream():
            items.append(NotificationRecord.model_validate(snap.to_dict()))
        return items

    async def mark_notification_read(self, notification_id: str) -> bool:
        doc_ref = self._client.collection("notifications").document(notification_id)
        snap = await doc_ref.get()
        if not snap.exists:
            return False
        await doc_ref.update({"read": True})
        return True

    async def save_handover(self, handover: HandoverRecord) -> None:
        await self._client.collection("handovers").document(handover.match_id).set(
            handover.model_dump(mode="json")
        )

    async def get_handover(self, match_id: str) -> HandoverRecord | None:
        snap = await self._client.collection("handovers").document(match_id).get()
        if not snap.exists:
            return None
        return HandoverRecord.model_validate(snap.to_dict())

    async def append_audit(self, event: AuditEvent) -> None:
        await self._client.collection("audit_events").document(event.id).set(
            event.model_dump(mode="json")
        )

    async def list_audit_events(
        self, entity_id: str | None = None, limit: int = 200
    ) -> list[AuditEvent]:
        from google.cloud.firestore_v1.base_query import FieldFilter

        field_filter = cast(Any, FieldFilter)
        ref: Any = self._client.collection("audit_events")
        if entity_id:
            ref = ref.where(filter=field_filter("entity_id", "==", entity_id))
        ref = ref.order_by("timestamp", direction=self._firestore.Query.DESCENDING).limit(limit)
        events: list[AuditEvent] = []
        async for snap in ref.stream():
            events.append(AuditEvent.model_validate(snap.to_dict()))
        return events

    async def get_cached_embedding(self, content_hash: str) -> list[float] | None:
        snap = await self._client.collection("embedding_cache").document(content_hash).get()
        if not snap.exists:
            return None
        data = snap.to_dict() or {}
        vec = data.get("vector")
        return [float(x) for x in vec] if isinstance(vec, list) else None

    async def set_cached_embedding(self, content_hash: str, embedding: list[float]) -> None:
        await self._client.collection("embedding_cache").document(content_hash).set(
            {"vector": embedding, "updated_at": utc_now().isoformat()}
        )

    async def get_cached_vision(self, content_hash: str) -> dict[str, Any] | None:
        snap = await self._client.collection("vision_cache").document(content_hash).get()
        if not snap.exists:
            return None
        return cast(dict[str, Any] | None, snap.to_dict())

    async def set_cached_vision(self, content_hash: str, payload: dict[str, Any]) -> None:
        await self._client.collection("vision_cache").document(content_hash).set(payload)

    async def clear_all(self) -> None:
        for coll in (
            "items",
            "matches",
            "challenges",
            "notifications",
            "handovers",
            "audit_events",
        ):
            async for snap in self._client.collection(coll).stream():
                await snap.reference.delete()


def create_repository(settings: Settings) -> Repository:
    """Instantiate configured Repository backend."""
    if settings.repository_backend == "firestore":
        return FirestoreRepository(
            project_id=settings.gcp_project_id,
            database=settings.firestore_database,
        )
    return InMemoryRepository()
