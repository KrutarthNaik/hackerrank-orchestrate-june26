"""Strategy A (direct prompting) vs Strategy B (evidence-first + deterministic layer)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from evidence_review.allegation import extract_claim_allegation
from evidence_review.cache import InferenceCache, build_inference_cache_key
from evidence_review.client import (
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
from evidence_review.dataset import get_evidence_requirements, get_user_history
from evidence_review.images import ImageValidationResult, validate_claim_images
from evidence_review.pricing import estimate_cost_usd
from evidence_review.prompting import (
    PROMPT_OUTPUT_KEYS,
    PROMPT_VERSION,
    ModelResponseError,
    _normalize_supporting_ids,
    _strip_json_fences,
    build_verification_prompt,
    parse_model_json_output,
)
from evidence_review.schemas import (
    CLAIM_STATUSES,
    ISSUE_TYPES,
    OBJECT_PARTS_BY_CATEGORY,
    RISK_FLAGS,
    SEVERITIES,
    ClaimInput,
    ClaimOutput,
    EvidenceRequirement,
    UserHistory,
    parse_lowercase_bool,
    parse_risk_flags,
)

from .metrics import EvaluationMetrics, compute_evaluation_metrics

MAX_ALLOWED_PRIMARY_CALLS: int = 40

STRATEGY_A_ID = "A"
STRATEGY_A_NAME = "Direct Structured Multimodal Prompting"
STRATEGY_A_PROMPT_VERSION = "eval_strategy_a_direct_v1"

STRATEGY_B_ID = "B"
STRATEGY_B_NAME = "Evidence-First Prompting + Deterministic Reasoning & Validation"
STRATEGY_B_PROMPT_VERSION = PROMPT_VERSION


class EvaluationBudgetError(RuntimeError):
    """Raised when evaluation primary calls or total attempts exceed configured limits."""


class SharedEvaluationBudget:
    """Thread-safe shared cap on primary calls and total attempts (including retries)."""

    def __init__(
        self,
        *,
        max_primary_calls: int = MAX_ALLOWED_PRIMARY_CALLS,
        max_total_attempts: int = 48,
    ) -> None:
        if not (0 <= max_primary_calls <= MAX_ALLOWED_PRIMARY_CALLS):
            raise ValueError(
                f"max_primary_calls must be between 0 and {MAX_ALLOWED_PRIMARY_CALLS}, got {max_primary_calls}"
            )
        if max_total_attempts < 0:
            raise ValueError(f"max_total_attempts must be >= 0, got {max_total_attempts}")
        self.max_primary_calls = max_primary_calls
        self.max_total_attempts = max_total_attempts
        self.primary_calls_started = 0
        self.primary_calls_succeeded = 0
        self.total_attempts = 0
        self._lock = threading.Lock()

    def reserve_primary_call(self) -> None:
        with self._lock:
            if self.primary_calls_started >= self.max_primary_calls:
                raise EvaluationBudgetError(
                    f"Primary evaluation call limit reached ({self.primary_calls_started}/{self.max_primary_calls})"
                )
            self.primary_calls_started += 1

    def reserve_attempt(self) -> None:
        with self._lock:
            if self.total_attempts >= self.max_total_attempts:
                raise EvaluationBudgetError(
                    f"Total evaluation attempt limit reached ({self.total_attempts}/{self.max_total_attempts})"
                )
            self.total_attempts += 1

    def record_primary_success(self) -> None:
        with self._lock:
            self.primary_calls_succeeded += 1


class BudgetedVisionClient:
    """VisionModelClient wrapper enforcing SharedEvaluationBudget on every attempt."""

    def __init__(self, inner: VisionModelClient, budget: SharedEvaluationBudget) -> None:
        self.inner = inner
        self.budget = budget

    def generate(
        self,
        prompt: str,
        images: Sequence[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        self.budget.reserve_attempt()
        response = self.inner.generate(prompt, images, config)
        self.budget.record_primary_success()
        return response


@dataclass(frozen=True)
class StrategyEvaluationRun:
    """Measured quality and operational outputs for one evaluated strategy."""

    strategy_id: str
    strategy_name: str
    prompt_version: str
    provider: str
    model: str
    predictions: list[ClaimOutput | None]
    errors_by_index: dict[int, str]
    metrics: EvaluationMetrics
    model_calls: int
    total_attempts: int
    retries: int
    cache_hits: int
    images_processed: int
    images_sent: int
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    estimated_cost_usd: float


def build_strategy_a_prompt(
    claim: ClaimInput,
    image_ids: Sequence[str],
    user_history: UserHistory | None,
    requirements: Sequence[EvidenceRequirement],
) -> str:
    """Direct structured prompt passing raw inputs without allegation extraction or reasoning rules."""
    req_lines = "\n".join(
        f"- {req.requirement_id}: {req.minimum_image_evidence}" for req in requirements
    )
    history_text = (
        "none"
        if user_history is None
        else (
            f"past_claims={user_history.past_claim_count}, rejected={user_history.rejected_claim}, "
            f"flags={';'.join(user_history.history_flags)}, summary={user_history.history_summary}"
        )
    )
    allowed_parts = OBJECT_PARTS_BY_CATEGORY[claim.claim_object]
    return (
        "Verify this damage claim from the submitted images and context.\n"
        f"Object: {claim.claim_object}\n"
        f"Conversation: {claim.user_claim}\n"
        f"Attached Image IDs: {', '.join(image_ids)}\n"
        f"User History: {history_text}\n"
        f"Requirements:\n{req_lines}\n\n"
        "Allowed values:\n"
        f"- evidence_standard_met: true | false\n"
        f"- valid_image: true | false\n"
        f"- claim_status: {', '.join(CLAIM_STATUSES)}\n"
        f"- issue_type: {', '.join(ISSUE_TYPES)}\n"
        f"- object_part: {', '.join(allowed_parts)}\n"
        f"- severity: {', '.join(SEVERITIES)}\n"
        f"- risk_flags: {', '.join(RISK_FLAGS)}\n\n"
        "Return ONLY a JSON object with keys: " + ", ".join(PROMPT_OUTPUT_KEYS) + "."
    )


def parse_strategy_a_output(raw_text: str, claim: ClaimInput) -> ClaimOutput:
    """Parse Strategy A JSON strictly against ClaimOutput without deterministic overrides."""
    cleaned = _strip_json_fences(raw_text)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ModelResponseError(f"Strategy A output is not valid JSON: {exc}") from exc

    if not isinstance(payload, dict):
        raise ModelResponseError("Strategy A JSON output must be an object")

    missing = [key for key in PROMPT_OUTPUT_KEYS if key not in payload]
    if missing:
        raise ModelResponseError(f"Strategy A JSON output missing keys: {missing!r}")

    claim_image_ids = [
        res_id
        for res_id in [Path(p.strip()).stem for p in claim.image_paths.split(";")]
    ]
    try:
        return ClaimOutput.from_input(
            claim,
            evidence_standard_met=parse_lowercase_bool(
                payload["evidence_standard_met"],
                "evidence_standard_met",
            ),
            evidence_standard_met_reason=str(payload["evidence_standard_met_reason"]).strip(),
            risk_flags=parse_risk_flags(payload["risk_flags"]),
            issue_type=str(payload["issue_type"]).strip(),
            object_part=str(payload["object_part"]).strip(),
            claim_status=str(payload["claim_status"]).strip(),
            claim_status_justification=str(payload["claim_status_justification"]).strip(),
            supporting_image_ids=_normalize_supporting_ids(
                payload["supporting_image_ids"],
                allowed_image_ids=claim_image_ids,
            ),
            valid_image=parse_lowercase_bool(payload["valid_image"], "valid_image"),
            severity=str(payload["severity"]).strip(),
        )
    except ValueError as exc:
        raise ModelResponseError(f"Strategy A output failed schema validation: {exc}") from exc


def apply_deterministic_consistency_layer(output: ClaimOutput) -> ClaimOutput:
    """Apply deterministic cross-field invariants without inventing evidence."""
    updated = output
    if updated.issue_type == "none" and updated.severity != "none":
        updated = replace(updated, severity="none")
    if updated.claim_status == "not_enough_information":
        if updated.evidence_standard_met or updated.severity != "unknown":
            updated = replace(
                updated,
                evidence_standard_met=False,
                severity="unknown",
            )
    return updated


def _unreadable_prediction(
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
        evidence_standard_met_reason=f"Submitted image(s) ({bad_ids}) are missing or unreadable.",
        risk_flags=flags,
        issue_type="unknown",
        object_part="unknown",
        claim_status="not_enough_information",
        claim_status_justification=f"No submitted image ({bad_ids}) was readable for verification.",
        supporting_image_ids="none",
        valid_image=False,
        severity="unknown",
    )


def evaluate_strategy(
    *,
    strategy_id: str,
    ground_truth: Sequence[ClaimOutput],
    dataset_dir: Path,
    history_by_user: Mapping[str, UserHistory],
    requirements: Sequence[EvidenceRequirement],
    base_config: EngineConfig,
    budget: SharedEvaluationBudget,
    client: VisionModelClient | None = None,
    cache: InferenceCache | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> StrategyEvaluationRun:
    """Evaluate Strategy A or Strategy B on ground_truth rows using input fields only."""
    if strategy_id == STRATEGY_A_ID:
        strategy_name = STRATEGY_A_NAME
        prompt_version = STRATEGY_A_PROMPT_VERSION
    elif strategy_id == STRATEGY_B_ID:
        strategy_name = STRATEGY_B_NAME
        prompt_version = STRATEGY_B_PROMPT_VERSION
    else:
        raise ValueError(f"Unknown strategy_id: {strategy_id!r}")

    # Disable optional second pass for fair initial comparison and enforce shared settings.
    config = replace(
        base_config,
        prompt_version=prompt_version,
        enable_second_pass=False,
        second_pass_max_requests=0,
    )
    raw_client: VisionModelClient = client if client is not None else HttpVisionClient()
    budgeted_client = BudgetedVisionClient(raw_client, budget)

    inputs = [row.to_claim_input() for row in ground_truth]
    predictions: list[ClaimOutput | None] = []
    errors_by_index: dict[int, str] = {}
    schema_invalid_count = 0
    model_calls = 0
    total_attempts = 0
    retries = 0
    cache_hits = 0
    images_processed = 0
    images_sent = 0
    input_tokens = 0
    output_tokens = 0

    start_t = time.perf_counter()
    for idx, claim in enumerate(inputs):
        validations = validate_claim_images(claim.image_paths, dataset_dir)
        valid_results = [res for res in validations if res.is_valid and res.resolved_path is not None]
        invalid_results = [res for res in validations if not res.is_valid]
        images_processed += len(valid_results)
        user_history = get_user_history(history_by_user, claim.user_id)

        if not valid_results:
            predictions.append(_unreadable_prediction(claim, validations, user_history))
            continue

        applicable_reqs = get_evidence_requirements(
            requirements,
            claim.claim_object,
            include_general=True,
        )
        cache_key = (
            build_inference_cache_key(
                claim=claim,
                validations=validations,
                user_history=user_history,
                requirements=applicable_reqs,
                config=config,
                stage="primary",
            )
            if cache is not None
            else None
        )
        cached = (
            cache.get(cache_key, claim)
            if (cache is not None and cache_key is not None)
            else None
        )
        if cached is not None:
            cache_hits += 1
            pred = (
                apply_deterministic_consistency_layer(cached.output)
                if strategy_id == STRATEGY_B_ID
                else cached.output
            )
            predictions.append(pred)
            continue

        budget.reserve_primary_call()
        encoded_images = [
            encode_image_for_model(
                res.resolved_path,
                image_id=res.image_id,
                max_side=config.max_image_side,
                jpeg_quality=config.jpeg_quality,
                fix_orientation=config.fix_orientation,
            )
            for res in valid_results
            if res.resolved_path is not None
        ]
        image_ids = [img.image_id for img in encoded_images]

        if strategy_id == STRATEGY_A_ID:
            prompt = build_strategy_a_prompt(claim, image_ids, user_history, applicable_reqs)
        else:
            allegation = extract_claim_allegation(claim.user_claim, claim.claim_object)
            prompt = build_verification_prompt(
                claim=claim,
                allegation=allegation,
                image_ids=image_ids,
                unreadable_image_ids=[res.image_id or res.raw_path for res in invalid_results],
                user_history=user_history,
                requirements=applicable_reqs,
            )

        response: ModelResponse | None = None
        last_transient: TransientAPIError | None = None
        for attempt in range(config.max_retries + 1):
            try:
                total_attempts += 1
                response = budgeted_client.generate(prompt, encoded_images, config)
                model_calls += 1
                break
            except (AuthenticationAPIError, NonRetryableAPIError, EvaluationBudgetError):
                raise
            except TransientAPIError as exc:
                last_transient = exc
                if attempt >= config.max_retries:
                    break
                delay = (
                    min(config.max_backoff_seconds, max(0.0, exc.retry_after_seconds))
                    if exc.retry_after_seconds is not None
                    else min(config.max_backoff_seconds, config.initial_backoff_seconds * (2**attempt))
                )
                retries += 1
                sleep_fn(delay)

        if response is None:
            errors_by_index[idx] = f"transient_failure: {last_transient}"
            predictions.append(None)
            continue

        images_sent += len(encoded_images)
        input_tokens += response.input_tokens
        output_tokens += response.output_tokens

        try:
            if strategy_id == STRATEGY_A_ID:
                parsed = parse_strategy_a_output(response.text, claim)
            else:
                parsed = apply_deterministic_consistency_layer(
                    parse_model_json_output(response.text, claim, user_history=user_history)
                )
        except ModelResponseError as exc:
            schema_invalid_count += 1
            errors_by_index[idx] = f"schema_error: {exc}"
            predictions.append(None)
            continue

        if cache is not None and cache_key is not None:
            cache.put(
                cache_key,
                parsed,
                config,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
            )
        predictions.append(parsed)

    latency_seconds = time.perf_counter() - start_t
    metrics = compute_evaluation_metrics(
        ground_truth,
        predictions,
        schema_invalid_count=schema_invalid_count,
    )
    est_cost = estimate_cost_usd(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        provider=config.provider,
        model=config.model,
        input_per_1m_override=config.input_cost_per_1m_tokens,
        output_per_1m_override=config.output_cost_per_1m_tokens,
    )
    return StrategyEvaluationRun(
        strategy_id=strategy_id,
        strategy_name=strategy_name,
        prompt_version=prompt_version,
        provider=config.provider,
        model=config.model,
        predictions=predictions,
        errors_by_index=errors_by_index,
        metrics=metrics,
        model_calls=model_calls,
        total_attempts=total_attempts,
        retries=retries,
        cache_hits=cache_hits,
        images_processed=images_processed,
        images_sent=images_sent,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_seconds=latency_seconds,
        estimated_cost_usd=est_cost,
    )
