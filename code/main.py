"""CLI entry point for Multi-Modal Evidence Review validation, verification, and packaging."""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.cache import CheckpointStore, InferenceCache  # noqa: E402
from evidence_review.client import (  # noqa: E402
    EngineConfig,
    InferenceError,
    SUPPORTED_PROVIDERS,
    VisionModelClient,
)
from evidence_review.dataset import (  # noqa: E402
    DatasetValidationReport,
    load_claims,
    load_evidence_requirements,
    load_sample_claims,
    load_user_history,
    validate_dataset_split,
)
from evidence_review.engine import (  # noqa: E402
    ClaimVerificationEngine,
    RequestBudgetExceededError,
)
from evidence_review.prompting import ModelResponseError  # noqa: E402
from evidence_review.schemas import (  # noqa: E402
    OutputValidationReport,
    validate_predictions_csv,
    write_predictions_csv,
)

_ZIP_EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        "__pycache__",
        ".cache",
        "checkpoints",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".venv",
        "venv",
        "build",
        "dist",
    }
)
_ZIP_EXCLUDED_SUFFIXES: tuple[str, ...] = (".pyc", ".pyo", ".pyd", ".log")


def _should_exclude_zip_file(filename: str) -> bool:
    if filename == "code.zip" or filename == ".env":
        return True
    if filename.startswith(".env.") and filename != ".env.example":
        return True
    if filename.endswith(".ckpt.jsonl") or ".sqlite3" in filename:
        return True
    return filename.endswith(_ZIP_EXCLUDED_SUFFIXES)


def build_submission_zip(code_dir: Path, zip_path: Path) -> list[str]:
    """Package runnable code/, docs, prompts, configs, and evaluation/ into a clean zip."""
    source_root = code_dir.resolve()
    resolved_zip = zip_path.resolve()
    archived_paths: list[str] = []

    files_to_pack: list[tuple[Path, str]] = []
    for root, dirnames, filenames in os.walk(source_root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in _ZIP_EXCLUDED_DIRS and not d.endswith(".egg-info")
        )
        root_path = Path(root)
        for filename in sorted(filenames):
            if _should_exclude_zip_file(filename):
                continue
            file_path = root_path / filename
            if file_path.resolve() == resolved_zip:
                continue
            arcname = f"code/{file_path.relative_to(source_root).as_posix()}"
            files_to_pack.append((file_path, arcname))

    resolved_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(resolved_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path, arcname in sorted(files_to_pack, key=lambda item: item[1]):
            zf.write(file_path, arcname=arcname)
            archived_paths.append(arcname)
    return archived_paths


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    repo_root = CODE_DIR.parent
    parser = argparse.ArgumentParser(
        description="Multi-Modal Evidence Review validation, verification, and packaging CLI",
    )
    parser.add_argument(
        "--dataset",
        choices=("sample", "test"),
        default="sample",
        help="Dataset split to inspect or verify (default: sample).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=repo_root / "dataset",
        help="Path to the dataset directory (default: ../dataset).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run CSV schema, lookup, and image readability validation (default mode).",
    )
    parser.add_argument(
        "--validate-output",
        type=Path,
        default=None,
        help="Validate a generated predictions CSV against the selected dataset split.",
    )
    parser.add_argument(
        "--package-zip",
        type=Path,
        default=None,
        help="Create a clean submission code.zip at the specified path.",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Run multimodal claim verification and write predictions CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path (implies --run; defaults to ../output.csv for test or ../sample_output.csv for sample).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N claims (useful for budgeted sample runs).",
    )
    parser.add_argument(
        "--max-requests",
        type=int,
        default=None,
        help="Maximum allowed primary vision model requests (overrides EVIDENCE_MAX_REQUESTS).",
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
        help="Vision model name override.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature override (default: 0.0).",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="SQLite inference cache path (default: ../.cache/inference_cache.sqlite3).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable persistent SQLite inference caching.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=None,
        help="JSONL checkpoint path for resume support (default: ../checkpoints/<dataset>.ckpt.jsonl).",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="Disable JSONL checkpoint/resume persistence.",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=None,
        help="Maximum retry attempts on transient API errors (0-5, default: 2).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="HTTP request timeout in seconds (default: 60.0).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Conservative worker concurrency (1-4, default: 1).",
    )
    parser.add_argument(
        "--max-image-side",
        type=int,
        default=None,
        help="Maximum pixel dimension after proportional resize (default: 1280).",
    )
    parser.add_argument(
        "--enable-second-pass",
        action="store_true",
        default=None,
        help="Enable optional second-pass review for genuinely ambiguous cases.",
    )
    parser.add_argument(
        "--second-pass-max-requests",
        type=int,
        default=None,
        help="Separate request budget for optional second-pass reviews (default: 0).",
    )
    return parser


def format_report(report: DatasetValidationReport) -> str:
    """Format a concise key-value validation summary."""
    categories = ", ".join(f"{k}={v}" for k, v in report.category_counts.items())
    status = "ok" if not report.errors else f"failed ({len(report.errors)} errors)"
    lines = [
        f"dataset: {report.split}",
        f"claims: {report.claims_count}",
        f"categories: {categories}",
        f"users_matched: {report.users_with_history}",
        f"users_missing_history: {report.users_missing_history}",
        f"evidence_rules_loaded: {report.evidence_rules_loaded}",
        f"images_valid: {report.valid_images}/{report.total_images}",
        f"images_invalid: {report.invalid_images}",
        f"status: {status}",
    ]
    if report.errors:
        lines.append("errors:")
        lines.extend(f"  - {err}" for err in report.errors[:10])
    return "\n".join(lines)


def format_output_validation(report: OutputValidationReport) -> str:
    """Format a concise validation report for output.csv."""
    lines = [
        f"output: {report.output_path}",
        f"exists: {str(report.exists).lower()}",
        f"valid_rows: {report.valid_rows}/{report.expected_rows}",
        f"status: {'valid' if report.is_valid else 'invalid'}",
    ]
    if report.errors:
        lines.append("errors:")
        lines.extend(f"  - {err}" for err in report.errors[:10])
    return "\n".join(lines)


def _load_split_inputs(dataset_dir: Path, split: str):
    if split == "sample":
        return [row.to_claim_input() for row in load_sample_claims(dataset_dir / "sample_claims.csv")]
    return load_claims(dataset_dir / "claims.csv")


def _run_verification(
    args: argparse.Namespace,
    *,
    client: VisionModelClient | None = None,
) -> int:
    dataset_dir: Path = args.dataset_dir
    if args.limit is not None and args.limit <= 0:
        print("--limit must be a positive integer", file=sys.stderr)
        return 2

    history_by_user = load_user_history(dataset_dir / "user_history.csv")
    requirements = load_evidence_requirements(dataset_dir / "evidence_requirements.csv")
    claims = _load_split_inputs(dataset_dir, args.dataset)
    default_output = (
        CODE_DIR.parent / "sample_output.csv"
        if args.dataset == "sample"
        else CODE_DIR.parent / "output.csv"
    )

    if args.limit is not None:
        claims = claims[: args.limit]

    output_path: Path = args.output if args.output is not None else default_output
    try:
        config = EngineConfig.from_env(
            provider=args.provider,
            model=args.model,
            max_requests=args.max_requests,
            temperature=args.temperature,
            timeout_seconds=args.timeout,
            max_concurrency=args.concurrency,
            max_retries=args.max_retries,
            max_image_side=args.max_image_side,
            enable_second_pass=args.enable_second_pass,
            second_pass_max_requests=args.second_pass_max_requests,
            env_paths=(CODE_DIR / ".env", CODE_DIR.parent / ".env"),
        )
    except ValueError as exc:
        print(f"error: invalid configuration: {exc}", file=sys.stderr)
        return 2

    cache_path = args.cache_path or (CODE_DIR.parent / ".cache" / "inference_cache.sqlite3")
    checkpoint_path = args.checkpoint_path or (
        CODE_DIR.parent / "checkpoints" / f"{args.dataset}.ckpt.jsonl"
    )
    checkpoint = None if args.no_checkpoint else CheckpointStore(checkpoint_path)
    cache_ctx = nullcontext(None) if args.no_cache else InferenceCache(cache_path)

    with cache_ctx as cache:
        engine = ClaimVerificationEngine(config=config, client=client, cache=cache)
        try:
            outputs = engine.verify_claims(
                claims,
                dataset_dir,
                history_by_user,
                requirements,
                checkpoint=checkpoint,
            )
        except (InferenceError, ModelResponseError, RequestBudgetExceededError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    write_predictions_csv(output_path, outputs, expected_inputs=claims)
    validation = validate_predictions_csv(output_path, claims)
    if not validation.is_valid:
        print(format_output_validation(validation), file=sys.stderr)
        return 2

    print(
        "\n".join(
            [
                f"dataset: {args.dataset}",
                f"provider: {config.provider}",
                f"model: {config.model}",
                f"claims_processed: {engine.stats.claims_processed}",
                f"requests_used: {engine.stats.requests_used}/{config.max_requests}",
                f"second_pass_requests_used: {engine.stats.second_pass_requests_used}/{config.second_pass_max_requests}",
                f"cache_hits: {engine.stats.cache_hits}",
                f"checkpoint_hits: {engine.stats.checkpoint_hits}",
                f"retries: {engine.stats.retries}",
                f"images_processed: {engine.stats.images_processed}",
                f"images_sent: {engine.stats.images_sent}",
                f"input_tokens: {engine.stats.input_tokens}",
                f"output_tokens: {engine.stats.output_tokens}",
                f"estimated_cost_usd: {engine.stats.estimated_cost_usd:.6f}",
                f"runtime_seconds: {engine.stats.runtime_seconds:.4f}",
                f"output_validation: valid ({validation.valid_rows}/{validation.expected_rows})",
                f"output: {output_path}",
            ]
        )
    )
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    client: VisionModelClient | None = None,
) -> int:
    """Run CLI command and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.package_zip is not None:
        archived = build_submission_zip(CODE_DIR, args.package_zip)
        print(f"zip_path: {args.package_zip}\nfiles_archived: {len(archived)}")
        return 0
    if args.validate_output is not None:
        expected = _load_split_inputs(args.dataset_dir, args.dataset)
        if args.limit is not None:
            expected = expected[: args.limit]
        report = validate_predictions_csv(args.validate_output, expected)
        print(format_output_validation(report))
        return 0 if report.is_valid else 1

    should_run = args.run or args.output is not None
    if should_run and not args.validate:
        return _run_verification(args, client=client)

    report = validate_dataset_split(args.dataset_dir, split=args.dataset)
    print(format_report(report))
    return 0 if not report.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
