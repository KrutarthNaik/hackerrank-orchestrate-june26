"""Core multimodal damage claim verification engine with explicit request budgeting."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .allegation import extract_claim_allegation
from .client import EngineConfig, HttpVisionClient, VisionModelClient, encode_image_for_model
from .dataset import get_evidence_requirements, get_user_history
from .images import ImageValidationResult, validate_claim_images
from .prompting import build_verification_prompt, parse_model_json_output
from .schemas import (
    ClaimInput,
    ClaimOutput,
    EvidenceRequirement,
    UserHistory,
    validate_input_preservation,
)


class RequestBudgetExceededError(RuntimeError):
    """Raised when processing claims would exceed EngineConfig.max_requests."""


@dataclass
class EngineStats:
    """Cumulative model call, image, and token accounting for an engine instance."""

    requests_used: int = 0
    claims_processed: int = 0
    images_sent: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


class ClaimVerificationEngine:
    """Single-request-per-claim multimodal damage verification engine."""

    def __init__(
        self,
        config: EngineConfig,
        client: VisionModelClient | None = None,
    ) -> None:
        self.config = config
        self.client: VisionModelClient = client if client is not None else HttpVisionClient()
        self.stats = EngineStats()

    @property
    def remaining_budget(self) -> int:
        """Number of model requests remaining within max_requests."""
        return max(0, self.config.max_requests - self.stats.requests_used)

    @staticmethod
    def _build_unreadable_fallback(
        claim: ClaimInput,
        validations: Sequence[ImageValidationResult],
        user_history: UserHistory | None,
    ) -> ClaimOutput:
        flags: list[str] = []
        if user_history is not None:
            for hist_flag in user_history.history_flags:
                if hist_flag != "none" and hist_flag not in flags:
                    flags.append(hist_flag)
        if "manual_review_required" not in flags:
            flags.append("manual_review_required")

        bad_ids = ", ".join(v.image_id or v.raw_path for v in validations)
        return ClaimOutput.from_input(
            claim,
            evidence_standard_met=False,
            evidence_standard_met_reason=(
                f"Submitted image(s) ({bad_ids}) are missing, unreadable, or in an unsupported format."
            ),
            risk_flags=flags,
            issue_type="unknown",
            object_part="unknown",
            claim_status="not_enough_information",
            claim_status_justification=(
                f"Cannot verify claim because no submitted image ({bad_ids}) could be read for automated review."
            ),
            supporting_image_ids="none",
            valid_image=False,
            severity="unknown",
        )

    def _verify_with_validations(
        self,
        claim: ClaimInput,
        validations: Sequence[ImageValidationResult],
        user_history: UserHistory | None,
        requirements: Sequence[EvidenceRequirement],
    ) -> ClaimOutput:
        valid_results = [res for res in validations if res.is_valid and res.resolved_path is not None]
        invalid_results = [res for res in validations if not res.is_valid]

        if not valid_results:
            self.stats.claims_processed += 1
            return self._build_unreadable_fallback(claim, validations, user_history)

        if self.stats.requests_used >= self.config.max_requests:
            raise RequestBudgetExceededError(
                f"Request budget exhausted ({self.stats.requests_used}/{self.config.max_requests})"
            )

        allegation = extract_claim_allegation(claim.user_claim, claim.claim_object)
        applicable_reqs = get_evidence_requirements(
            requirements,
            claim.claim_object,
            include_general=True,
        )
        encoded_images = [
            encode_image_for_model(
                res.resolved_path,
                image_id=res.image_id,
                max_side=self.config.max_image_side,
            )
            for res in valid_results
            if res.resolved_path is not None
        ]
        prompt = build_verification_prompt(
            claim=claim,
            allegation=allegation,
            image_ids=[img.image_id for img in encoded_images],
            unreadable_image_ids=[res.image_id or res.raw_path for res in invalid_results],
            user_history=user_history,
            requirements=applicable_reqs,
        )

        self.stats.requests_used += 1
        response = self.client.generate(prompt, encoded_images, self.config)
        self.stats.images_sent += len(encoded_images)
        self.stats.input_tokens += response.input_tokens
        self.stats.output_tokens += response.output_tokens
        self.stats.claims_processed += 1

        return parse_model_json_output(response.text, claim, user_history=user_history)

    def verify_claim(
        self,
        claim: ClaimInput,
        dataset_dir: Path,
        user_history: UserHistory | None,
        requirements: Sequence[EvidenceRequirement],
    ) -> ClaimOutput:
        """Verify one claim using at most one multimodal model request."""
        validations = validate_claim_images(claim.image_paths, dataset_dir)
        return self._verify_with_validations(claim, validations, user_history, requirements)

    def verify_claims(
        self,
        claims: Sequence[ClaimInput],
        dataset_dir: Path,
        history_by_user: Mapping[str, UserHistory],
        requirements: Sequence[EvidenceRequirement],
    ) -> list[ClaimOutput]:
        """Verify claims in order, checking request budget before issuing model calls."""
        cached_validations = [
            validate_claim_images(claim.image_paths, dataset_dir)
            for claim in claims
        ]
        required_calls = sum(
            1 for results in cached_validations if any(res.is_valid for res in results)
        )
        if required_calls > self.remaining_budget:
            raise RequestBudgetExceededError(
                f"Batch requires {required_calls} model requests, exceeding remaining budget ({self.remaining_budget})"
            )

        outputs = [
            self._verify_with_validations(
                claim,
                validations,
                get_user_history(history_by_user, claim.user_id),
                requirements,
            )
            for claim, validations in zip(claims, cached_validations)
        ]
        validate_input_preservation(claims, outputs)
        return outputs
