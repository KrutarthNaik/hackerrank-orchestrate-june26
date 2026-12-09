"""Runnable evaluation entry point comparing Strategy A vs Strategy B on sample_claims.csv."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.cache import InferenceCache  # noqa: E402
from evidence_review.client import (  # noqa: E402
    AuthenticationAPIError,
    EngineConfig,
    MissingCredentialsError,
    NonRetryableAPIError,
    SUPPORTED_PROVIDERS,
    VisionModelClient,
)
from evidence_review.dataset import (  # noqa: E402
    load_claims,
    load_evidence_requirements,
    load_sample_claims,
    load_user_history,
)
from evidence_review.images import parse_image_paths  # noqa: E402
from evidence_review.schemas import validate_predictions_csv  # noqa: E402

from evaluation.report import (  # noqa: E402
    compare_strategies_per_sample,
    render_evaluation_report,
    select_final_strategy,
)
from evaluation.strategies import (  # noqa: E402
    EvaluationBudgetError,
    MAX_ALLOWED_PRIMARY_CALLS,
    STRATEGY_A_ID,
    STRATEGY_B_ID,
    SharedEvaluationBudget,
    evaluate_strategy,
)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser for sample evaluation."""
    parser = argparse.ArgumentParser(
        description="Evaluate Strategy A vs Strategy B on dataset/sample_claims.csv.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=REPO_ROOT / "dataset",
        help="Path to dataset directory (default: ../../dataset).",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=EVAL_DIR / "evaluation_report.md",
        help="Destination Markdown report path (default: code/evaluation/evaluation_report.md).",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=REPO_ROOT / ".cache" / "inference_cache.sqlite3",
        help="SQLite inference cache path shared across smoke and full sample evaluation.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable SQLite cache (not recommended; disables smoke result reuse).",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Vision provider override (gemini or openai).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Vision model override.",
    )
    parser.add_argument(
        "--smoke-size",
        type=int,
        default=2,
        help="Initial smoke-test rows per strategy before full 20-row sample run (default: 2).",
    )
    parser.add_argument(
        "--max-primary-calls",
        type=int,
        default=MAX_ALLOWED_PRIMARY_CALLS,
        help="Hard cap on successful primary calls for both strategies combined (max 40).",
    )
    parser.add_argument(
        "--max-total-attempts",
        type=int,
        default=48,
        help="Separate bounded limit on total model attempts including retries (default: 48).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Max retries per transient API error (default: 2).",
    )
    parser.add_argument(
        "--fail-on-blocked",
        action="store_true",
        help="Return exit code 2 when live evaluation is blocked by missing credentials/budget.",
    )
    return parser


def run_evaluation(
    *,
    dataset_dir: Path,
    report_path: Path,
    cache_path: Path | None,
    provider: str | None = None,
    model: str | None = None,
    smoke_size: int = 2,
    max_primary_calls: int = MAX_ALLOWED_PRIMARY_CALLS,
    max_total_attempts: int = 48,
    max_retries: int = 2,
    client: VisionModelClient | None = None,
) -> tuple[int, str, SharedEvaluationBudget]:
    """Execute smoke + full sample evaluation (or write honest blocked report) and return status."""
    ground_truth = load_sample_claims(dataset_dir / "sample_claims.csv")
    test_claims = load_claims(dataset_dir / "claims.csv")
    history_by_user = load_user_history(dataset_dir / "user_history.csv")
    requirements = load_evidence_requirements(dataset_dir / "evidence_requirements.csv")

    sample_image_count = sum(len(parse_image_paths(row.image_paths)) for row in ground_truth)
    test_image_count = sum(len(parse_image_paths(row.image_paths)) for row in test_claims)

    config = EngineConfig.from_env(
        provider=provider,
        model=model,
        max_requests=max_primary_calls,
        max_retries=max_retries,
        enable_second_pass=False,
        second_pass_max_requests=0,
        env_paths=(CODE_DIR / ".env", REPO_ROOT / ".env"),
    )
    budget = SharedEvaluationBudget(
        max_primary_calls=max_primary_calls,
        max_total_attempts=max_total_attempts,
    )

    run_a = None
    run_b = None
    smoke_calls_used = 0
    blocked_reason: str | None = None
    per_sample_rows = []

    if client is None and not config.api_key:
        key_hint = "GEMINI_API_KEY" if config.provider == "gemini" else "OPENAI_API_KEY"
        blocked_reason = (
            f"Missing API credentials for provider '{config.provider}' ({key_hint} not set)."
        )
    else:
        cache_ctx = nullcontext(None) if cache_path is None else InferenceCache(cache_path)
        with cache_ctx as cache:
            try:
                if smoke_size > 0:
                    smoke_rows = ground_truth[:smoke_size]
                    smoke_a = evaluate_strategy(
                        strategy_id=STRATEGY_A_ID,
                        ground_truth=smoke_rows,
                        dataset_dir=dataset_dir,
                        history_by_user=history_by_user,
                        requirements=requirements,
                        base_config=config,
                        budget=budget,
                        client=client,
                        cache=cache,
                    )
                    smoke_b = evaluate_strategy(
                        strategy_id=STRATEGY_B_ID,
                        ground_truth=smoke_rows,
                        dataset_dir=dataset_dir,
                        history_by_user=history_by_user,
                        requirements=requirements,
                        base_config=config,
                        budget=budget,
                        client=client,
                        cache=cache,
                    )
                    smoke_calls_used = smoke_a.model_calls + smoke_b.model_calls

                run_a = evaluate_strategy(
                    strategy_id=STRATEGY_A_ID,
                    ground_truth=ground_truth,
                    dataset_dir=dataset_dir,
                    history_by_user=history_by_user,
                    requirements=requirements,
                    base_config=config,
                    budget=budget,
                    client=client,
                    cache=cache,
                )
                run_b = evaluate_strategy(
                    strategy_id=STRATEGY_B_ID,
                    ground_truth=ground_truth,
                    dataset_dir=dataset_dir,
                    history_by_user=history_by_user,
                    requirements=requirements,
                    base_config=config,
                    budget=budget,
                    client=client,
                    cache=cache,
                )
                per_sample_rows = compare_strategies_per_sample(
                    ground_truth,
                    run_a.predictions,
                    run_b.predictions,
                )
            except (
                MissingCredentialsError,
                AuthenticationAPIError,
                NonRetryableAPIError,
                EvaluationBudgetError,
            ) as exc:
                blocked_reason = str(exc)
                run_a = None
                run_b = None

    test_output_report = validate_predictions_csv(REPO_ROOT / "output.csv", test_claims)
    selection = select_final_strategy(run_a, run_b, blocked_reason=blocked_reason)
    report_text = render_evaluation_report(
        config=config,
        budget=budget,
        sample_count=len(ground_truth),
        sample_image_count=sample_image_count,
        test_count=len(test_claims),
        test_image_count=test_image_count,
        run_a=run_a,
        run_b=run_b,
        smoke_calls_used=smoke_calls_used,
        selection=selection,
        blocked_reason=blocked_reason,
        per_sample_rows=per_sample_rows,
        test_output_report=test_output_report,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(report_text)

    summary_lines = [
        f"status: {'blocked' if blocked_reason else 'completed'}",
        f"provider: {config.provider}",
        f"model: {config.model}",
        f"primary_calls: {budget.primary_calls_succeeded}/{budget.max_primary_calls}",
        f"total_attempts: {budget.total_attempts}/{budget.max_total_attempts}",
        f"selected_strategy: {selection.selected_name}",
        f"report: {report_path}",
    ]
    if blocked_reason:
        summary_lines.append(f"blocker: {blocked_reason}")
    summary = "\n".join(summary_lines)
    return (2 if blocked_reason else 0), summary, budget


def main(
    argv: Sequence[str] | None = None,
    *,
    client: VisionModelClient | None = None,
) -> int:
    """CLI entry point for evaluation/main.py."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.smoke_size < 0:
        print("--smoke-size must be >= 0", file=sys.stderr)
        return 2
    cache_path = None if args.no_cache else args.cache_path
    code, summary, _ = run_evaluation(
        dataset_dir=args.dataset_dir,
        report_path=args.report_path,
        cache_path=cache_path,
        provider=args.provider,
        model=args.model,
        smoke_size=args.smoke_size,
        max_primary_calls=args.max_primary_calls,
        max_total_attempts=args.max_total_attempts,
        max_retries=args.max_retries,
        client=client,
    )
    print(summary)
    if code != 0 and args.fail_on_blocked:
        return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
