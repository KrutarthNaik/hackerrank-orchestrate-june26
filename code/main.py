"""CLI entry point for Multi-Modal Evidence Review dataset validation."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from evidence_review.dataset import DatasetValidationReport, validate_dataset_split  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    default_dataset_dir = CODE_DIR.parent / "dataset"
    parser = argparse.ArgumentParser(
        description="Multi-Modal Evidence Review foundation CLI",
    )
    parser.add_argument(
        "--dataset",
        choices=("sample", "test"),
        default="sample",
        help="Dataset split to inspect and validate (default: sample).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=default_dataset_dir,
        help="Path to the dataset directory (default: ../dataset).",
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="Run CSV schema, lookup, and image readability validation.",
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


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI command and return process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    # Foundation stage performs non-AI dataset/schema/image validation by default.
    _ = args.validate
    report = validate_dataset_split(args.dataset_dir, split=args.dataset)
    print(format_report(report))
    return 0 if not report.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
