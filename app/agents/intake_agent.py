"""IntakeAgent: validates inputs, strips image EXIF, and extracts attributes + private facts."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass

from app.agents.base import BaseAgent
from app.config import Settings
from app.models.enums import ReportType, WorkflowState
from app.models.schemas import ItemCreate, ItemInternal, utc_now
from app.services.gemini_client import GeminiAIClient
from app.services.security import sanitize_text, validate_and_sanitize_image
from app.services.storage import ImageStorage


@dataclass(frozen=True)
class IntakeInput:
    """Typed input payload for IntakeAgent."""

    report: ItemCreate
    image_bytes: bytes | None = None
    extra_verification_facts: list[str] | None = None


@dataclass(frozen=True)
class IntakeOutput:
    """Typed output payload produced by IntakeAgent."""

    item: ItemInternal
    from_cache: bool
    used_fallback: bool


class IntakeAgent(BaseAgent[IntakeInput, IntakeOutput]):
    """Extracts structured attributes and private verification facts from new reports."""

    name = "IntakeAgent"

    def __init__(
        self,
        settings: Settings,
        ai_client: GeminiAIClient,
        storage: ImageStorage,
    ) -> None:
        super().__init__()
        self._settings = settings
        self._ai = ai_client
        self._storage = storage

    async def run(self, data: IntakeInput) -> IntakeOutput:
        """Validate/sanitize uploaded image, extract attributes & facts, and compute embedding."""
        report = data.report
        image_key: str | None = None
        image_url: str | None = None
        image_bytes_clean: bytes | None = None
        image_mime: str | None = None
        image_hash = "noimg"

        if data.image_bytes:
            sanitized = validate_and_sanitize_image(
                data.image_bytes,
                max_bytes=self._settings.max_upload_bytes,
            )
            image_bytes_clean = sanitized.data
            image_mime = sanitized.content_type
            image_key = sanitized.filename
            image_hash = sanitized.sha256
            image_url = await self._storage.save(
                filename=sanitized.filename,
                data=sanitized.data,
                content_type=sanitized.content_type,
            )

        clean_title = sanitize_text(report.title, max_length=120)
        clean_desc = sanitize_text(report.description, max_length=2000)

        content_material = (
            f"{report.report_type.value}|{clean_title.lower()}|{clean_desc.lower()}|{image_hash}"
        )
        content_hash = hashlib.sha256(content_material.encode("utf-8")).hexdigest()

        analysis = await self._ai.extract_item_analysis(
            title=clean_title,
            description=clean_desc,
            report_type=report.report_type,
            content_hash=content_hash,
            image_bytes=image_bytes_clean,
            image_mime=image_mime,
        )

        # Merge any deterministic demo verification facts for FOUND items only
        verification_facts: list[str] = []
        if report.report_type == ReportType.FOUND:
            combined_facts = list(analysis.verification_facts)
            if data.extra_verification_facts:
                combined_facts.extend(
                    sanitize_text(f, max_length=160)
                    for f in data.extra_verification_facts
                    if f.strip()
                )
            verification_facts = list(dict.fromkeys(combined_facts))[:5]

        # Build canonical semantic text for embedding (cached by content_hash)
        attr = analysis.attributes
        semantic_text = " ".join(
            part
            for part in [
                clean_title,
                clean_desc,
                attr.category.value.replace("_", " "),
                attr.brand or "",
                " ".join(attr.colors),
                attr.material or "",
                " ".join(attr.distinguishing_marks),
                " ".join(attr.visible_text),
            ]
            if part
        )
        emb_hash = hashlib.sha256(semantic_text.lower().encode("utf-8")).hexdigest()
        embedding = await self._ai.embed_text(semantic_text, content_hash=emb_hash)

        now = utc_now()
        item = ItemInternal(
            id=uuid.uuid4().hex[:12],
            report_type=report.report_type,
            title=clean_title,
            description=clean_desc,
            timestamp=report.timestamp,
            location=report.location,
            contact_email=str(report.contact_email),
            contact_name=sanitize_text(report.contact_name, max_length=100),
            image_key=image_key,
            image_url=image_url,
            attributes=analysis.attributes,
            verification_facts=verification_facts,
            embedding=embedding,
            content_hash=content_hash,
            workflow_state=WorkflowState.REPORTED,
            created_at=now,
            updated_at=now,
        )

        self.logger.info(
            "IntakeAgent processed %s item %s (category=%s, cache=%s, fallback=%s)",
            item.report_type.value,
            item.id,
            item.attributes.category.value,
            analysis.from_cache,
            analysis.used_fallback,
        )
        return IntakeOutput(
            item=item,
            from_cache=analysis.from_cache,
            used_fallback=analysis.used_fallback,
        )
