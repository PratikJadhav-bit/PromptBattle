"""Email notification provider interface with a safe stubbed implementation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EmailDispatchResult:
    """Result of dispatching an email notification."""

    delivered: bool
    provider: str
    recipient_masked: str
    subject: str


class EmailProvider(ABC):
    """Interface for sending verification and handover notifications via email.

    To plug in a real provider (e.g., SendGrid, Gmail API, or Cloud Tasks + SMTP):
    1. Subclass `EmailProvider` and implement `send_email`.
    2. Inject API credentials via Secret Manager into `Settings`.
    3. Wire the provider in `create_email_provider(settings)`.
    """

    @abstractmethod
    async def send_email(
        self,
        recipient_email: str,
        recipient_masked: str,
        subject: str,
        body: str,
    ) -> EmailDispatchResult:
        """Send an email notification without logging raw PII."""


class StubEmailProvider(EmailProvider):
    """No-op provider that records dispatches safely in memory without external SMTP."""

    def __init__(self) -> None:
        self.sent_messages: list[EmailDispatchResult] = []

    async def send_email(
        self,
        recipient_email: str,
        recipient_masked: str,
        subject: str,
        body: str,
    ) -> EmailDispatchResult:
        # Intentionally never log recipient_email or raw body PII
        _ = (recipient_email, body)
        result = EmailDispatchResult(
            delivered=True,
            provider="stub",
            recipient_masked=recipient_masked,
            subject=subject,
        )
        self.sent_messages.append(result)
        logger.info("StubEmailProvider dispatched '%s' to %s", subject, recipient_masked)
        return result


def create_email_provider(provider_name: str = "stub") -> EmailProvider:
    """Factory returning the configured EmailProvider."""
    _ = provider_name
    return StubEmailProvider()
