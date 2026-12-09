"""VerifierAgent: generates non-leaking questions and evaluates ownership with anti-injection."""

from __future__ import annotations

from dataclasses import dataclass

from app.agents.base import BaseAgent
from app.config import Settings
from app.models.schemas import (
    ItemInternal,
    MatchRecord,
    VerificationChallengeInternal,
    VerificationResult,
    VerificationSubmission,
    utc_now,
)
from app.services.gemini_client import GeminiAIClient


@dataclass(frozen=True)
class VerifierPrepareInput:
    """Input to generate an ownership challenge for a candidate match."""

    match: MatchRecord
    found_item: ItemInternal


@dataclass(frozen=True)
class VerifierEvalInput:
    """Input to evaluate a claimant's verification submission."""

    challenge: VerificationChallengeInternal
    found_item: ItemInternal
    lost_item: ItemInternal
    submission: VerificationSubmission


@dataclass(frozen=True)
class VerifierEvalOutput:
    """Typed output from VerifierAgent evaluation."""

    updated_challenge: VerificationChallengeInternal
    result: VerificationResult


class VerifierAgent(BaseAgent[VerifierEvalInput, VerifierEvalOutput]):
    """Generates non-leaking questions and evaluates untrusted claimant answers safely."""

    name = "VerifierAgent"

    def __init__(self, settings: Settings, ai_client: GeminiAIClient) -> None:
        super().__init__()
        self._settings = settings
        self._ai = ai_client

    async def prepare_challenge(
        self, data: VerifierPrepareInput
    ) -> VerificationChallengeInternal:
        """Create 3 non-leaking questions from the found item's private verification_facts."""
        facts = data.found_item.verification_facts or [
            f"Specific details of {data.found_item.title}",
            "Distinguishing marks or accessories",
            "Contents or configuration details",
        ]
        questions = await self._ai.generate_verification_questions(
            title=data.found_item.title,
            facts=facts,
        )
        now = utc_now()
        challenge = VerificationChallengeInternal(
            match_id=data.match.id,
            found_item_id=data.found_item.id,
            questions=questions,
            attempts_used=0,
            max_attempts=self._settings.max_verification_attempts,
            locked_out=False,
            passed=False,
            created_at=now,
            updated_at=now,
        )
        self.logger.info("Prepared 3 verification questions for match %s", data.match.id)
        return challenge

    async def run(self, data: VerifierEvalInput) -> VerifierEvalOutput:
        """Evaluate claimant answers with attempt tracking, lockout, and injection defense."""
        challenge = data.challenge.model_copy(deep=True)
        if challenge.locked_out or challenge.attempts_used >= challenge.max_attempts:
            challenge.locked_out = True
            return VerifierEvalOutput(
                updated_challenge=challenge,
                result=VerificationResult(
                    match_id=challenge.match_id,
                    passed=False,
                    confidence=0.0,
                    reasoning="Maximum verification attempts reached; this claim is locked.",
                    attempts_remaining=0,
                    locked_out=True,
                ),
            )

        if challenge.passed:
            return VerifierEvalOutput(
                updated_challenge=challenge,
                result=VerificationResult(
                    match_id=challenge.match_id,
                    passed=True,
                    confidence=challenge.last_confidence or 1.0,
                    reasoning=challenge.last_reasoning or "Ownership already verified.",
                    attempts_remaining=max(0, challenge.max_attempts - challenge.attempts_used),
                    locked_out=False,
                    revealed_finder_contact=(
                        f"{data.found_item.contact_name} <{data.found_item.contact_email}>"
                    ),
                    revealed_owner_contact=(
                        f"{data.lost_item.contact_name} <{data.lost_item.contact_email}>"
                    ),
                ),
            )

        eval_outcome = await self._ai.evaluate_verification_answers(
            questions=challenge.questions,
            expected_facts=data.found_item.verification_facts,
            claimant_answers=data.submission.answers,
        )

        challenge.attempts_used += 1
        challenge.passed = eval_outcome.passed
        challenge.last_confidence = eval_outcome.confidence
        challenge.last_reasoning = eval_outcome.reasoning
        challenge.updated_at = utc_now()

        if not challenge.passed and challenge.attempts_used >= challenge.max_attempts:
            challenge.locked_out = True

        attempts_remaining = max(0, challenge.max_attempts - challenge.attempts_used)
        self.logger.info(
            "Verification attempt %d/%d for match %s -> passed=%s confidence=%.2f",
            challenge.attempts_used,
            challenge.max_attempts,
            challenge.match_id,
            challenge.passed,
            eval_outcome.confidence,
        )

        result = VerificationResult(
            match_id=challenge.match_id,
            passed=challenge.passed,
            confidence=eval_outcome.confidence,
            reasoning=eval_outcome.reasoning,
            attempts_remaining=attempts_remaining,
            locked_out=challenge.locked_out,
            revealed_finder_contact=(
                f"{data.found_item.contact_name} <{data.found_item.contact_email}>"
                if challenge.passed
                else None
            ),
            revealed_owner_contact=(
                f"{data.lost_item.contact_name} <{data.lost_item.contact_email}>"
                if challenge.passed
                else None
            ),
        )
        return VerifierEvalOutput(updated_challenge=challenge, result=result)
