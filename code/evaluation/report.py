"""Per-sample diff comparison, strategy selection, and Markdown evaluation reporting."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from evidence_review.client import EngineConfig
from evidence_review.pricing import resolve_model_pricing
from evidence_review.prompting import PROMPT_OUTPUT_KEYS
from evidence_review.schemas import ClaimOutput, OutputValidationReport

from .strategies import (
    STRATEGY_A_NAME,
    STRATEGY_B_NAME,
    SharedEvaluationBudget,
    StrategyEvaluationRun,
)

_CASE_RE = re.compile(r"/(case_\d+)/")


@dataclass(frozen=True)
class SampleComparisonRow:
    """Per-sample comparison across ground truth, Strategy A, and Strategy B."""

    row_index: int
    case_id: str
    user_id: str
    claim_object: str
    expected_status: str
    strategy_a_status: str
    strategy_b_status: str
    a_matches_gt: bool
    b_matches_gt: bool
    differing_fields: tuple[str, ...]


@dataclass(frozen=True)
class StrategySelection:
    """Final strategy decision based on quality, reliability, and operational cost."""

    selected_id: str
    selected_name: str
    is_provisional: bool
    score_a: float | None
    score_b: float | None
    rationale: str


def _extract_case_id(image_paths: str, row_index: int) -> str:
    match = _CASE_RE.search(image_paths.replace("\\", "/"))
    return match.group(1) if match else f"row_{row_index:03d}"


def compare_strategies_per_sample(
    ground_truth: Sequence[ClaimOutput],
    preds_a: Sequence[ClaimOutput | None],
    preds_b: Sequence[ClaimOutput | None],
) -> list[SampleComparisonRow]:
    """Compare Strategy A and Strategy B outputs field-by-field against ground truth."""
    rows: list[SampleComparisonRow] = []
    for idx, (gt, pred_a, pred_b) in enumerate(zip(ground_truth, preds_a, preds_b)):
        row_a = pred_a.to_csv_row() if pred_a is not None else None
        row_b = pred_b.to_csv_row() if pred_b is not None else None
        if row_a is None and row_b is None:
            diffs: tuple[str, ...] = ("both_failed",)
        elif row_a is None or row_b is None:
            diffs = ("completion_mismatch",)
        else:
            diffs = tuple(key for key in PROMPT_OUTPUT_KEYS if row_a[key] != row_b[key])

        status_a = pred_a.claim_status if pred_a is not None else "FAILED"
        status_b = pred_b.claim_status if pred_b is not None else "FAILED"
        rows.append(
            SampleComparisonRow(
                row_index=idx,
                case_id=_extract_case_id(gt.image_paths, idx),
                user_id=gt.user_id,
                claim_object=gt.claim_object,
                expected_status=gt.claim_status,
                strategy_a_status=status_a,
                strategy_b_status=status_b,
                a_matches_gt=(pred_a is not None and pred_a.claim_status == gt.claim_status),
                b_matches_gt=(pred_b is not None and pred_b.claim_status == gt.claim_status),
                differing_fields=diffs,
            )
        )
    return rows


def _composite_quality_score(run: StrategyEvaluationRun) -> float:
    m = run.metrics
    weighted = (
        0.30 * m.claim_status_macro_f1
        + 0.20 * m.claim_status_accuracy
        + 0.10 * m.evidence_sufficiency_accuracy
        + 0.10 * m.valid_image_accuracy
        + 0.075 * m.issue_type_accuracy
        + 0.075 * m.object_part_accuracy
        + 0.05 * m.severity_accuracy
        + 0.05 * m.risk_flags.f1
        + 0.05 * m.supporting_image_ids.f1
    )
    return m.completion_rate * weighted


def select_final_strategy(
    run_a: StrategyEvaluationRun | None,
    run_b: StrategyEvaluationRun | None,
    *,
    blocked_reason: str | None = None,
) -> StrategySelection:
    """Select the final strategy from measured metrics or document provisional default."""
    if blocked_reason or run_a is None or run_b is None:
        return StrategySelection(
            selected_id="B",
            selected_name=f"Strategy B — {STRATEGY_B_NAME} (Provisional)",
            is_provisional=True,
            score_a=None,
            score_b=None,
            rationale=(
                "Live sample evaluation is blocked due to missing API credentials or quota, so no empirical "
                "winner could be measured yet. Strategy B remains the provisional default because it adds "
                "conversation allegation extraction, prompt-injection stripping, user-history risk-flag "
                "preservation, and deterministic schema consistency checks at negligible token overhead."
            ),
        )

    score_a = _composite_quality_score(run_a)
    score_b = _composite_quality_score(run_b)
    key_a = (
        round(score_a, 6),
        round(run_a.metrics.schema_validity_rate, 6),
        -round(run_a.estimated_cost_usd, 8),
        -round(run_a.latency_seconds, 6),
    )
    key_b = (
        round(score_b, 6),
        round(run_b.metrics.schema_validity_rate, 6),
        -round(run_b.estimated_cost_usd, 8),
        -round(run_b.latency_seconds, 6),
    )
    if key_b >= key_a:
        return StrategySelection(
            selected_id="B",
            selected_name=f"Strategy B — {STRATEGY_B_NAME}",
            is_provisional=False,
            score_a=score_a,
            score_b=score_b,
            rationale=(
                f"Selected Strategy B (composite quality×completion score {score_b:.4f} vs {score_a:.4f}; "
                f"macro F1 {run_b.metrics.claim_status_macro_f1:.3f} vs {run_a.metrics.claim_status_macro_f1:.3f}; "
                f"completion {run_b.metrics.completion_rate:.1%} vs {run_a.metrics.completion_rate:.1%}; "
                f"estimated cost ${run_b.estimated_cost_usd:.6f} vs ${run_a.estimated_cost_usd:.6f})."
            ),
        )
    return StrategySelection(
        selected_id="A",
        selected_name=f"Strategy A — {STRATEGY_A_NAME}",
        is_provisional=False,
        score_a=score_a,
        score_b=score_b,
        rationale=(
            f"Selected Strategy A (composite quality×completion score {score_a:.4f} vs {score_b:.4f}; "
            f"macro F1 {run_a.metrics.claim_status_macro_f1:.3f} vs {run_b.metrics.claim_status_macro_f1:.3f}; "
            f"estimated cost ${run_a.estimated_cost_usd:.6f} vs ${run_b.estimated_cost_usd:.6f})."
        ),
    )


def _fmt_pct(val: float) -> str:
    return f"{val * 100:.1f}%"


def _fmt_prf(p: float, r: float, f1: float) -> str:
    return f"P={p:.3f} / R={r:.3f} / F1={f1:.3f}"


def render_evaluation_report(
    *,
    config: EngineConfig,
    budget: SharedEvaluationBudget,
    sample_count: int,
    sample_image_count: int,
    test_count: int,
    test_image_count: int,
    run_a: StrategyEvaluationRun | None,
    run_b: StrategyEvaluationRun | None,
    smoke_calls_used: int,
    selection: StrategySelection,
    blocked_reason: str | None = None,
    per_sample_rows: Sequence[SampleComparisonRow] = (),
    test_output_report: OutputValidationReport | None = None,
) -> str:
    """Render evaluation_report.md with strictly factual results or explicit block status."""
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    pricing = resolve_model_pricing(
        provider=config.provider,
        model=config.model,
        input_per_1m_override=config.input_cost_per_1m_tokens,
        output_per_1m_override=config.output_cost_per_1m_tokens,
    )

    # Full test-set projection anchored on observed average tokens/call if available,
    # or explicitly labeled estimation assumptions when live evaluation was blocked.
    if run_b is not None and run_b.model_calls > 0:
        avg_in = run_b.input_tokens / run_b.model_calls
        avg_out = run_b.output_tokens / run_b.model_calls
        projection_basis = f"Observed Strategy B averages ({avg_in:.0f} input, {avg_out:.0f} output tokens/call)"
    else:
        avg_in = 1500.0
        avg_out = 250.0
        projection_basis = "Placeholder assumption (1,500 input / 250 output tokens/call; live measurement blocked)"

    proj_in_tokens = int(round(avg_in * test_count))
    proj_out_tokens = int(round(avg_out * test_count))
    proj_cost_usd = (
        (proj_in_tokens / 1_000_000.0) * pricing.input_per_1m_usd
        + (proj_out_tokens / 1_000_000.0) * pricing.output_per_1m_usd
    )

    lines: list[str] = [
        "# Evaluation Report — Multi-Modal Evidence Review",
        "",
        f"- **Generated (UTC):** `{timestamp}`",
        f"- **Evaluation Dataset:** `dataset/sample_claims.csv` (`{sample_count}` claims, `{sample_image_count}` images)",
        f"- **Target Test Dataset (Not Executed):** `dataset/claims.csv` (`{test_count}` claims, `{test_image_count}` images)",
        f"- **Base Model Configuration:** provider=`{config.provider}`, model=`{config.model}`, temperature=`{config.temperature}`, max_image_side=`{config.max_image_side}`, jpeg_quality=`{config.jpeg_quality}`, fix_orientation=`{config.fix_orientation}`, second_pass=`{config.enable_second_pass}`",
        f"- **Shared Budget Guard:** primary calls `{budget.primary_calls_succeeded}/{budget.max_primary_calls}` (smoke calls used: `{smoke_calls_used}`), total attempts `{budget.total_attempts}/{budget.max_total_attempts}`",
        "",
    ]

    if blocked_reason:
        lines.extend(
            [
                "## Execution Status: BLOCKED",
                "",
                f"> **Live evaluation did not execute:** `{blocked_reason}`",
                ">",
                "> No accuracy, token usage, latency, or cost metrics were fabricated. Configure `GEMINI_API_KEY` or `OPENAI_API_KEY` in environment variables (or `.env`) and re-run `python code/evaluation/main.py` to populate measured live metrics.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Execution Status: COMPLETED",
                "",
                f"Both strategies completed evaluation on `dataset/sample_claims.csv` using `{budget.primary_calls_succeeded}` primary model calls (`{budget.total_attempts}` total attempts including retries) and shared SQLite caching.",
                "",
            ]
        )

    lines.extend(
        [
            "## Strategies Compared",
            "",
            f"- **Strategy A (`{STRATEGY_A_NAME}`):** Single-request direct structured JSON prompt containing the raw conversation, attached images, user history summary, category requirements, and allowed schema enums (`prompt_version=eval_strategy_a_direct_v1`).",
            f"- **Strategy B (`{STRATEGY_B_NAME}`):** Conversation allegation extraction + prompt-injection filtering, evidence-first reasoning prompt (`prompt_version=v1`, shared with `code/main.py`), user-history `risk_flags` preservation, and deterministic cross-field consistency normalization.",
            "",
        ]
    )

    if run_a is not None and run_b is not None:
        ma, mb = run_a.metrics, run_b.metrics
        lines.extend(
            [
                "## Quality & Reliability Metrics (`dataset/sample_claims.csv`)",
                "",
                "| Metric | Strategy A (Direct) | Strategy B (Evidence-First) |",
                "|---|---:|---:|",
                f"| Claims Completed | {ma.completed_claims}/{ma.total_claims} ({_fmt_pct(ma.completion_rate)}) | {mb.completed_claims}/{mb.total_claims} ({_fmt_pct(mb.completion_rate)}) |",
                f"| Failures | {ma.failures} | {mb.failures} |",
                f"| Schema Validity Rate | {_fmt_pct(ma.schema_validity_rate)} (invalid={ma.schema_invalid_count}) | {_fmt_pct(mb.schema_validity_rate)} (invalid={mb.schema_invalid_count}) |",
                f"| Claim Status Accuracy | {_fmt_pct(ma.claim_status_accuracy)} | {_fmt_pct(mb.claim_status_accuracy)} |",
                f"| Claim Status Macro F1 | {ma.claim_status_macro_f1:.3f} | {mb.claim_status_macro_f1:.3f} |",
                f"| Evidence Sufficiency Accuracy | {_fmt_pct(ma.evidence_sufficiency_accuracy)} | {_fmt_pct(mb.evidence_sufficiency_accuracy)} |",
                f"| Valid Image Accuracy | {_fmt_pct(ma.valid_image_accuracy)} | {_fmt_pct(mb.valid_image_accuracy)} |",
                f"| Issue Type Accuracy | {_fmt_pct(ma.issue_type_accuracy)} | {_fmt_pct(mb.issue_type_accuracy)} |",
                f"| Object Part Accuracy | {_fmt_pct(ma.object_part_accuracy)} | {_fmt_pct(mb.object_part_accuracy)} |",
                f"| Severity Accuracy | {_fmt_pct(ma.severity_accuracy)} | {_fmt_pct(mb.severity_accuracy)} |",
                f"| Risk Flags (Micro P/R/F1) | {_fmt_prf(ma.risk_flags.precision, ma.risk_flags.recall, ma.risk_flags.f1)} | {_fmt_prf(mb.risk_flags.precision, mb.risk_flags.recall, mb.risk_flags.f1)} |",
                f"| Supporting Image IDs (Micro P/R/F1) | {_fmt_prf(ma.supporting_image_ids.precision, ma.supporting_image_ids.recall, ma.supporting_image_ids.f1)} | {_fmt_prf(mb.supporting_image_ids.precision, mb.supporting_image_ids.recall, mb.supporting_image_ids.f1)} |",
                "",
                "## Operational Metrics",
                "",
                "| Operational Metric | Strategy A | Strategy B |",
                "|---|---:|---:|",
                f"| Model Calls (New Inference) | {run_a.model_calls} | {run_b.model_calls} |",
                f"| Total Attempts (incl. Retries) | {run_a.total_attempts} | {run_b.total_attempts} |",
                f"| Retries | {run_a.retries} | {run_b.retries} |",
                f"| Cache Hits (Smoke Reuse) | {run_a.cache_hits} | {run_b.cache_hits} |",
                f"| Images Processed | {run_a.images_processed} | {run_b.images_processed} |",
                f"| Images Sent to Model | {run_a.images_sent} | {run_b.images_sent} |",
                f"| Input Tokens | {run_a.input_tokens} | {run_b.input_tokens} |",
                f"| Output Tokens | {run_a.output_tokens} | {run_b.output_tokens} |",
                f"| Runtime / Latency (s) | {run_a.latency_seconds:.3f} | {run_b.latency_seconds:.3f} |",
                f"| Estimated Cost (USD) | ${run_a.estimated_cost_usd:.6f} | ${run_b.estimated_cost_usd:.6f} |",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Quality & Operational Metrics",
                "",
                "Not available — live model inference did not run (`0` primary calls executed).",
                "",
            ]
        )

    if per_sample_rows:
        lines.extend(
            [
                "## Per-Sample Predictions & Strategy Differences",
                "",
                "| # | Case | User | Object | Expected | Strategy A | Strategy B | Differing Fields |",
                "|---:|---|---|---|---|---|---|---|",
            ]
        )
        for row in per_sample_rows:
            diffs = ", ".join(row.differing_fields) if row.differing_fields else "none"
            lines.append(
                f"| {row.row_index} | {row.case_id} | {row.user_id} | {row.claim_object} | "
                f"{row.expected_status} | {row.strategy_a_status} | {row.strategy_b_status} | {diffs} |"
            )
        lines.append("")

    lines.extend(
        [
            "## Operational Analysis & Full Test-Set Projection",
            "",
            f"- **Pricing Assumption:** `{config.provider}/{config.model}` at `${pricing.input_per_1m_usd:.2f}` / 1M input tokens and `${pricing.output_per_1m_usd:.2f}` / 1M output tokens (`{pricing.source}`).",
            f"- **Full Test-Set Scope (`dataset/claims.csv`):** `{test_count}` claims, `{test_image_count}` images -> `{test_count}` primary model calls (single request per claim with all images attached; `0` calls for any row lacking readable images).",
            f"- **Estimated Test-Set Token & Cost Projection:** `{projection_basis}` -> ~`{proj_in_tokens:,}` input tokens, ~`{proj_out_tokens:,}` output tokens, estimated cost ~`${proj_cost_usd:.4f}` USD.",
            "- **RPM / TPM & Reliability Controls:**",
            "  - One multimodal request per claim avoids `N_images × N_fields` call amplification (~`1.86` images/claim on test set in one batch call).",
            "  - Images are EXIF-oriented, proportionally capped at `1280px` max side, and 4:4:4 JPEG-encoded in memory (including AVIF-to-JPEG normalization for the 8 AVIF-encoded test images).",
            "  - Conservative worker concurrency (`1`–`4`, default `1`), bounded exponential backoff (`initial=1.0s`, `max=16.0s`, honoring `Retry-After`), SQLite content-hash caching, and JSONL checkpoint/resume prevent duplicate calls under RPM/TPM limits or partial interruptions.",
            "",
            "## Limitations",
            "",
            "- `dataset/sample_claims.csv` contains 20 labeled cases, so small absolute differences (1–2 rows) represent 5–10% accuracy shifts.",
            "- Token cost estimates use published list-price assumptions unless overridden via `EVIDENCE_INPUT_COST_PER_1M` / `EVIDENCE_OUTPUT_COST_PER_1M`.",
            "- Optional second-pass ambiguity review is disabled during initial strategy comparison to preserve strict 1-call/claim cost parity.",
            "",
            "## Final Strategy Selection",
            "",
            f"- **Selected Strategy:** `{selection.selected_name}`",
            f"- **Provisional:** `{'yes' if selection.is_provisional else 'no'}`",
            f"- **Rationale:** {selection.rationale}",
            "",
        ]
    )
    if test_output_report is not None:
        if test_output_report.is_valid:
            out_status = f"valid ({test_output_report.valid_rows}/{test_output_report.expected_rows})"
        elif not test_output_report.exists:
            out_status = (
                f"not generated ({test_output_report.valid_rows}/{test_output_report.expected_rows} "
                "completed; blocked pending live API credentials and completed sample evaluation)"
            )
        else:
            out_status = (
                f"invalid ({test_output_report.valid_rows}/{test_output_report.expected_rows} valid; "
                f"{len(test_output_report.errors)} errors)"
            )
        lines.extend(
            [
                "## Test Dataset Processing Status (`dataset/claims.csv`)",
                "",
                f"- **Output File:** `{test_output_report.output_path.name}`",
                f"- **Completed & Validated Predictions:** `{test_output_report.valid_rows}/{test_output_report.expected_rows}`",
                f"- **Validation Status:** {out_status}",
                "",
            ]
        )
    return "\n".join(lines)
