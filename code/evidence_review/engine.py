"""Core multimodal damage claim verification engine with caching, retries, and budgeting."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

from .allegation import extract_claim_allegation
from .cache import CheckpointStore, InferenceCache, build_inference_cache_key
from .client import (
    AuthenticationAPIError,
    EncodedImage,
    EngineConfig,
    HttpVisionClient,
    ModelResponse,
    NonRetryableAPIError,
    TransientAPIError,
    VisionModelClient,
    encode_image_for_model,
)
from .dataset import get_evidence_requirements, get_user_history
from .images import ImageValidationResult, validate_claim_images
from .pricing import estimate_cost_usd
from .prompting import (
    build_second_pass_prompt,
    build_verification_prompt,
    needs_second_pass_review,
    parse_model_json_output,
)
from .schemas import (
    ClaimInput,
    ClaimOutput,
    EvidenceRequirement,
    UserHistory,
    validate_input_preservation,
)


class RequestBudgetExceededError(RuntimeError):
    """Raised when processing claims would exceed the configured request budget."""


@dataclass
class EngineStats:
    """Cumulative model call, cache, retry, image, token, runtime, and cost accounting."""

    requests_used: int = 0
    primary_requests_used: int = 0
    second_pass_requests_used: int = 0
    claims_processed: int = 0
    images_sent: int = 0
    images_processed: int = 0
    cache_hits: int = 0
    checkpoint_hits: int = 0
    retries: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    runtime_seconds: float = 0.0
    estimated_cost_usd: float = 0.0


class ClaimVerificationEngine:
    """Cached, retry-bounded multimodal damage verification engine."""

    def __init__(
        self,
        config: EngineConfig,
        client: VisionModelClient | None = None,
        *,
        cache: InferenceCache | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self.client: VisionModelClient = client if client is not None else HttpVisionClient()
        self.cache = cache
        self._sleep_fn = sleep_fn
        self._lock = threading.Lock()
        self.stats = EngineStats()

    @property
    def remaining_budget(self) -> int:
        """Number of primary model requests remaining within max_requests."""
        with self._lock:
            return max(0, self.config.max_requests - self.stats.primary_requests_used)

    @property
    def remaining_second_pass_budget(self) -> int:
        """Number of second-pass requests remaining within second_pass_max_requests."""
        with self._lock:
            return max(
                0,
                self.config.second_pass_max_requests - self.stats.second_pass_requests_used,
            )

    def _update_cost_unlocked(self) -> None:
        self.stats.estimated_cost_usd = estimate_cost_usd(
            input_tokens=self.stats.input_tokens,
            output_tokens=self.stats.output_tokens,
            provider=self.config.provider,
            model=self.config.model,
            input_per_1m_override=self.config.input_cost_per_1m_tokens,
            output_per_1m_override=self.config.output_cost_per_1m_tokens,
        )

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

    def _call_with_retries(
        self,
        prompt: str,
        images: Sequence[EncodedImage],
    ) -> ModelResponse:
        for attempt in range(self.config.max_retries + 1):
            try:
                return self.client.generate(prompt, images, self.config)
            except (AuthenticationAPIError, NonRetryableAPIError):
                raise
            except TransientAPIError as exc:
                if attempt >= self.config.max_retries:
                    raise
                if exc.retry_after_seconds is not None:
                    delay = min(
                        self.config.max_backoff_seconds,
                        max(0.0, exc.retry_after_seconds),
                    )
                else:
                    delay = min(
                        self.config.max_backoff_seconds,
                        self.config.initial_backoff_seconds * (2**attempt),
                    )
                with self._lock:
                    self.stats.retries += 1
                self._sleep_fn(delay)
        raise AssertionError("Unreachable retry loop exit")

    def _encode_valid_images(
        self,
        valid_results: Sequence[ImageValidationResult],
    ) -> list[EncodedImage]:
        return [
            encode_image_for_model(
                res.resolved_path,
                image_id=res.image_id,
                max_side=self.config.max_image_side,
                jpeg_quality=self.config.jpeg_quality,
                fix_orientation=self.config.fix_orientation,
            )
            for res in valid_results
            if res.resolved_path is not None
        ]

    def _reserve_primary_slot(self) -> None:
        with self._lock:
            if self.stats.primary_requests_used >= self.config.max_requests:
                raise RequestBudgetExceededError(
                    f"Request budget exhausted ({self.stats.primary_requests_used}/{self.config.max_requests})"
                )
            self.stats.primary_requests_used += 1
            self.stats.requests_used += 1

    def _try_reserve_second_pass_slot(self) -> bool:
        with self._lock:
            if self.stats.second_pass_requests_used >= self.config.second_pass_max_requests:
                return False
            self.stats.second_pass_requests_used += 1
            self.stats.requests_used += 1
            return True

    def _verify_with_validations(
        self,
        claim: ClaimInput,
        validations: Sequence[ImageValidationResult],
        user_history: UserHistory | None,
        requirements: Sequence[EvidenceRequirement],
    ) -> ClaimOutput:
        valid_results = [res for res in validations if res.is_valid and res.resolved_path is not None]
        invalid_results = [res for res in validations if not res.is_valid]

        with self._lock:
            self.stats.images_processed += len(valid_results)

        if not valid_results:
            with self._lock:
                self.stats.claims_processed += 1
            return self._build_unreadable_fallback(claim, validations, user_history)

        applicable_reqs = get_evidence_requirements(
            requirements,
            claim.claim_object,
            include_general=True,
        )
        allegation = None
        encoded_images: list[EncodedImage] | None = None

        primary_key = (
            build_inference_cache_key(
                claim=claim,
                validations=validations,
                user_history=user_history,
                requirements=applicable_reqs,
                config=self.config,
                stage="primary",
            )
            if self.cache is not None
            else None
        )
        cached_primary = (
            self.cache.get(primary_key, claim)
            if (self.cache is not None and primary_key is not None)
            else None
        )

        if cached_primary is not None:
            with self._lock:
                self.stats.cache_hits += 1
            first_pass = cached_primary.output
        else:
            self._reserve_primary_slot()
            allegation = extract_claim_allegation(claim.user_claim, claim.claim_object)
            encoded_images = self._encode_valid_images(valid_results)
            prompt = build_verification_prompt(
                claim=claim,
                allegation=allegation,
                image_ids=[img.image_id for img in encoded_images],
                unreadable_image_ids=[res.image_id or res.raw_path for res in invalid_results],
                user_history=user_history,
                requirements=applicable_reqs,
            )
            response = self._call_with_retries(prompt, encoded_images)
            with self._lock:
                self.stats.images_sent += len(encoded_images)
                self.stats.input_tokens += response.input_tokens
                self.stats.output_tokens += response.output_tokens
                self._update_cost_unlocked()
            first_pass = parse_model_json_output(response.text, claim, user_history=user_history)
            if self.cache is not None and primary_key is not None:
                self.cache.put(
                    primary_key,
                    first_pass,
                    self.config,
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                )

        final_output = first_pass
        if self.config.enable_second_pass and needs_second_pass_review(first_pass, len(valid_results)):
            second_key = (
                build_inference_cache_key(
                    claim=claim,
                    validations=validations,
                    user_history=user_history,
                    requirements=applicable_reqs,
                    config=self.config,
                    stage="second_pass",
                    first_pass=first_pass,
                )
                if self.cache is not None
                else None
            )
            cached_second = (
                self.cache.get(second_key, claim)
                if (self.cache is not None and second_key is not None)
                else None
            )
            if cached_second is not None:
                with self._lock:
                    self.stats.cache_hits += 1
                final_output = cached_second.output
            elif self._try_reserve_second_pass_slot():
                if allegation is None:
                    allegation = extract_claim_allegation(claim.user_claim, claim.claim_object)
                if encoded_images is None:
                    encoded_images = self._encode_valid_images(valid_results)
                second_prompt = build_second_pass_prompt(
                    claim=claim,
                    allegation=allegation,
                    image_ids=[img.image_id for img in encoded_images],
                    unreadable_image_ids=[res.image_id or res.raw_path for res in invalid_results],
                    user_history=user_history,
                    requirements=applicable_reqs,
                    first_pass=first_pass,
                )
                second_response = self._call_with_retries(second_prompt, encoded_images)
                with self._lock:
                    self.stats.images_sent += len(encoded_images)
                    self.stats.input_tokens += second_response.input_tokens
                    self.stats.output_tokens += second_response.output_tokens
                    self._update_cost_unlocked()
                final_output = parse_model_json_output(
                    second_response.text,
                    claim,
                    user_history=user_history,
                )
                if self.cache is not None and second_key is not None:
                    self.cache.put(
                        second_key,
                        final_output,
                        self.config,
                        input_tokens=second_response.input_tokens,
                        output_tokens=second_response.output_tokens,
                    )

        with self._lock:
            self.stats.claims_processed += 1
        return final_output

    def verify_claim(
        self,
        claim: ClaimInput,
        dataset_dir: Path,
        user_history: UserHistory | None,
        requirements: Sequence[EvidenceRequirement],
    ) -> ClaimOutput:
        """Verify one claim with caching, retries, and request budget enforcement."""
        start_t = time.perf_counter()
        try:
            validations = validate_claim_images(claim.image_paths, dataset_dir)
            return self._verify_with_validations(claim, validations, user_history, requirements)
        finally:
            with self._lock:
                self.stats.runtime_seconds += time.perf_counter() - start_t

    def verify_claims(
        self,
        claims: Sequence[ClaimInput],
        dataset_dir: Path,
        history_by_user: Mapping[str, UserHistory],
        requirements: Sequence[EvidenceRequirement],
        *,
        checkpoint: CheckpointStore | None = None,
    ) -> list[ClaimOutput]:
        """Verify claims with checkpoint resume, cache lookup, and conservative concurrency."""
        batch_start = time.perf_counter()
        try:
            completed = checkpoint.load_completed(claims) if checkpoint is not None else {}
            if completed:
                with self._lock:
                    self.stats.checkpoint_hits += len(completed)
                    self.stats.claims_processed += len(completed)

            pending_indices = [idx for idx in range(len(claims)) if idx not in completed]
            validations_by_idx = {
                idx: validate_claim_images(claims[idx].image_paths, dataset_dir)
                for idx in pending_indices
            }

            # Count only uncached pending claims that have at least one readable image.
            required_calls = 0
            for idx in pending_indices:
                vals = validations_by_idx[idx]
                if not any(res.is_valid for res in vals):
                    continue
                if self.cache is not None:
                    claim = claims[idx]
                    reqs = get_evidence_requirements(
                        requirements,
                        claim.claim_object,
                        include_general=True,
                    )
                    key = build_inference_cache_key(
                        claim=claim,
                        validations=vals,
                        user_history=get_user_history(history_by_user, claim.user_id),
                        requirements=reqs,
                        config=self.config,
                        stage="primary",
                    )
                    if self.cache.get(key, claim) is not None:
                        continue
                required_calls += 1

            if required_calls > self.remaining_budget:
                raise RequestBudgetExceededError(
                    f"Batch requires {required_calls} uncached model requests, "
                    f"exceeding remaining budget ({self.remaining_budget})"
                )

            results_by_idx: dict[int, ClaimOutput] = dict(completed)

            def _process_one(idx: int) -> ClaimOutput:
                claim = claims[idx]
                return self._verify_with_validations(
                    claim,
                    validations_by_idx[idx],
                    get_user_history(history_by_user, claim.user_id),
                    requirements,
                )

            if self.config.max_concurrency <= 1 or len(pending_indices) <= 1:
                for idx in pending_indices:
                    out = _process_one(idx)
                    results_by_idx[idx] = out
                    if checkpoint is not None:
                        checkpoint.record(idx, claims[idx], out)
            else:
                workers = min(self.config.max_concurrency, len(pending_indices))
                with ThreadPoolExecutor(max_workers=workers) as executor:
                    future_to_idx = {
                        executor.submit(_process_one, idx): idx for idx in pending_indices
                    }
                    try:
                        for future in as_completed(future_to_idx):
                            idx = future_to_idx[future]
                            out = future.result()
                            results_by_idx[idx] = out
                            if checkpoint is not None:
                                checkpoint.record(idx, claims[idx], out)
                    except BaseException:
                        for pending_future in future_to_idx:
                            pending_future.cancel()
                        raise

            outputs = [results_by_idx[idx] for idx in range(len(claims))]
            validate_input_preservation(claims, outputs)
            return outputs
        finally:
            with self._lock:
                self.stats.runtime_seconds += time.perf_counter() - batch_start
