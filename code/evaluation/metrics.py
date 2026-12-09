"""Evaluation metrics for single-label, macro F1, multi-label, and schema reliability."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evidence_review.schemas import CLAIM_STATUSES, ClaimOutput


@dataclass(frozen=True)
class MultiLabelMetrics:
    """Micro-averaged precision, recall, and F1 for semicolon-delimited label sets."""

    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class EvaluationMetrics:
    """Complete quality and reliability metrics for an evaluation run."""

    total_claims: int
    completed_claims: int
    failures: int
    schema_invalid_count: int
    schema_validity_rate: float
    completion_rate: float
    claim_status_accuracy: float
    claim_status_macro_f1: float
    evidence_sufficiency_accuracy: float
    valid_image_accuracy: float
    issue_type_accuracy: float
    object_part_accuracy: float
    severity_accuracy: float
    risk_flags: MultiLabelMetrics
    supporting_image_ids: MultiLabelMetrics


def compute_macro_f1(
    expected: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str] = CLAIM_STATUSES,
) -> float:
    """Compute unweighted macro-averaged F1 across the given class labels."""
    if not expected:
        return 0.0
    f1_scores: list[float] = []
    for label in labels:
        tp = sum(1 for e, p in zip(expected, predicted) if e == label and p == label)
        fp = sum(1 for e, p in zip(expected, predicted) if e != label and p == label)
        fn = sum(1 for e, p in zip(expected, predicted) if e == label and p != label)
        if tp == 0:
            f1_scores.append(0.0)
        else:
            precision = tp / (tp + fp)
            recall = tp / (tp + fn)
            f1_scores.append((2.0 * precision * recall) / (precision + recall))
    return sum(f1_scores) / len(labels)


def _active_set(values: Sequence[str]) -> set[str]:
    return {item for item in values if item and item != "none"}


def compute_multilabel_prf1(
    expected_sets: Sequence[set[str]],
    predicted_sets: Sequence[set[str]],
) -> MultiLabelMetrics:
    """Compute micro-averaged precision, recall, and F1 across multi-label predictions."""
    if not expected_sets:
        return MultiLabelMetrics(precision=0.0, recall=0.0, f1=0.0)
    tp = 0
    fp = 0
    fn = 0
    for exp_set, pred_set in zip(expected_sets, predicted_sets):
        tp += len(exp_set & pred_set)
        fp += len(pred_set - exp_set)
        fn += len(exp_set - pred_set)

    if tp == 0 and fp == 0 and fn == 0:
        return MultiLabelMetrics(precision=1.0, recall=1.0, f1=1.0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    return MultiLabelMetrics(precision=precision, recall=recall, f1=f1)


def compute_evaluation_metrics(
    ground_truth: Sequence[ClaimOutput],
    predictions: Sequence[ClaimOutput | None],
    *,
    schema_invalid_count: int = 0,
) -> EvaluationMetrics:
    """Compute exact quality, multi-label, schema validity, and completion metrics."""
    if len(ground_truth) != len(predictions):
        raise ValueError(
            f"Ground truth ({len(ground_truth)}) and predictions ({len(predictions)}) length mismatch"
        )

    total = len(ground_truth)
    pairs = [(gt, pred) for gt, pred in zip(ground_truth, predictions) if pred is not None]
    completed = len(pairs)
    failures = total - completed
    completion_rate = completed / total if total > 0 else 0.0
    schema_validity_rate = (total - schema_invalid_count) / total if total > 0 else 0.0

    if completed == 0:
        zero_ml = MultiLabelMetrics(precision=0.0, recall=0.0, f1=0.0)
        return EvaluationMetrics(
            total_claims=total,
            completed_claims=0,
            failures=failures,
            schema_invalid_count=schema_invalid_count,
            schema_validity_rate=schema_validity_rate,
            completion_rate=0.0,
            claim_status_accuracy=0.0,
            claim_status_macro_f1=0.0,
            evidence_sufficiency_accuracy=0.0,
            valid_image_accuracy=0.0,
            issue_type_accuracy=0.0,
            object_part_accuracy=0.0,
            severity_accuracy=0.0,
            risk_flags=zero_ml,
            supporting_image_ids=zero_ml,
        )

    def _acc(fn) -> float:
        return sum(1 for gt, pred in pairs if fn(gt) == fn(pred)) / completed

    expected_statuses = [gt.claim_status for gt, _ in pairs]
    predicted_statuses = [pred.claim_status for _, pred in pairs]

    risk_metrics = compute_multilabel_prf1(
        [_active_set(tuple(gt.risk_flags)) for gt, _ in pairs],
        [_active_set(tuple(pred.risk_flags)) for _, pred in pairs],
    )
    img_metrics = compute_multilabel_prf1(
        [_active_set(tuple(gt.supporting_image_ids)) for gt, _ in pairs],
        [_active_set(tuple(pred.supporting_image_ids)) for _, pred in pairs],
    )

    return EvaluationMetrics(
        total_claims=total,
        completed_claims=completed,
        failures=failures,
        schema_invalid_count=schema_invalid_count,
        schema_validity_rate=schema_validity_rate,
        completion_rate=completion_rate,
        claim_status_accuracy=_acc(lambda r: r.claim_status),
        claim_status_macro_f1=compute_macro_f1(expected_statuses, predicted_statuses),
        evidence_sufficiency_accuracy=_acc(lambda r: r.evidence_standard_met),
        valid_image_accuracy=_acc(lambda r: r.valid_image),
        issue_type_accuracy=_acc(lambda r: r.issue_type),
        object_part_accuracy=_acc(lambda r: r.object_part),
        severity_accuracy=_acc(lambda r: r.severity),
        risk_flags=risk_metrics,
        supporting_image_ids=img_metrics,
    )
