"""CSV dataset loading, user history lookup, requirements filtering, and validation."""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .images import validate_claim_images
from .schemas import (
    CLAIM_OBJECTS,
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    ClaimInput,
    ClaimOutput,
    EvidenceRequirement,
    UserHistory,
    parse_risk_flags,
)

USER_HISTORY_COLUMNS: tuple[str, ...] = (
    "user_id",
    "past_claim_count",
    "accept_claim",
    "manual_review_claim",
    "rejected_claim",
    "last_90_days_claim_count",
    "history_flags",
    "history_summary",
)

EVIDENCE_REQUIREMENT_COLUMNS: tuple[str, ...] = (
    "requirement_id",
    "claim_object",
    "applies_to",
    "minimum_image_evidence",
)


@dataclass(frozen=True)
class DatasetValidationReport:
    """Summary report produced by validating a dataset split."""

    split: str
    claims_count: int
    users_with_history: int
    users_missing_history: int
    evidence_rules_loaded: int
    total_images: int
    valid_images: int
    invalid_images: int
    category_counts: dict[str, int]
    errors: tuple[str, ...]


def _read_csv_rows(csv_path: Path, expected_columns: tuple[str, ...]) -> list[dict[str, str]]:
    """Read CSV rows and validate exact header column names and order."""
    with open(csv_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV file or missing header: {csv_path}")
        if tuple(reader.fieldnames) != expected_columns:
            raise ValueError(
                f"Unexpected columns in {csv_path.name}: expected {expected_columns}, got {tuple(reader.fieldnames)}"
            )
        return list(reader)


def load_claims(csv_path: Path) -> list[ClaimInput]:
    """Load input claims from claims.csv preserving row order and raw fields."""
    rows = _read_csv_rows(csv_path, INPUT_COLUMNS)
    return [ClaimInput.from_csv_row(row, strict_column_order=True) for row in rows]


def load_sample_claims(csv_path: Path) -> list[ClaimOutput]:
    """Load labeled sample claims from sample_claims.csv."""
    rows = _read_csv_rows(csv_path, OUTPUT_COLUMNS)
    return [ClaimOutput.from_csv_row(row, strict_column_order=True) for row in rows]


def load_user_history(csv_path: Path) -> dict[str, UserHistory]:
    """Load user_history.csv indexed by user_id."""
    rows = _read_csv_rows(csv_path, USER_HISTORY_COLUMNS)
    history_by_user: dict[str, UserHistory] = {}
    for row in rows:
        user_id = row["user_id"]
        if user_id in history_by_user:
            raise ValueError(f"Duplicate user_id in user_history.csv: {user_id!r}")
        history_by_user[user_id] = UserHistory(
            user_id=user_id,
            past_claim_count=int(row["past_claim_count"]),
            accept_claim=int(row["accept_claim"]),
            manual_review_claim=int(row["manual_review_claim"]),
            rejected_claim=int(row["rejected_claim"]),
            last_90_days_claim_count=int(row["last_90_days_claim_count"]),
            history_flags=parse_risk_flags(row["history_flags"]),
            history_summary=row["history_summary"],
        )
    return history_by_user


def get_user_history(
    history_by_user: Mapping[str, UserHistory],
    user_id: str,
) -> UserHistory | None:
    """Retrieve user history for user_id, or None when unavailable."""
    return history_by_user.get(user_id)


def load_evidence_requirements(csv_path: Path) -> list[EvidenceRequirement]:
    """Load evidence_requirements.csv in file order."""
    rows = _read_csv_rows(csv_path, EVIDENCE_REQUIREMENT_COLUMNS)
    return [
        EvidenceRequirement(
            requirement_id=row["requirement_id"],
            claim_object=row["claim_object"],
            applies_to=row["applies_to"],
            minimum_image_evidence=row["minimum_image_evidence"],
        )
        for row in rows
    ]


def get_evidence_requirements(
    requirements: Sequence[EvidenceRequirement],
    claim_object: str,
    include_general: bool = True,
) -> list[EvidenceRequirement]:
    """Return evidence requirements for claim_object (plus 'all' if requested)."""
    if claim_object not in CLAIM_OBJECTS:
        raise ValueError(f"claim_object must be one of {CLAIM_OBJECTS}, got {claim_object!r}")
    allowed = {claim_object, "all"} if include_general else {claim_object}
    return [req for req in requirements if req.claim_object in allowed]


def validate_dataset_split(dataset_dir: Path, split: str = "sample") -> DatasetValidationReport:
    """Validate CSV schemas, lookups, and submitted images for a dataset split."""
    if split not in {"sample", "test"}:
        raise ValueError(f"split must be 'sample' or 'test', got {split!r}")

    history_by_user = load_user_history(dataset_dir / "user_history.csv")
    requirements = load_evidence_requirements(dataset_dir / "evidence_requirements.csv")

    if split == "sample":
        claims: list[ClaimInput] = [
            row.to_claim_input() for row in load_sample_claims(dataset_dir / "sample_claims.csv")
        ]
    else:
        claims = load_claims(dataset_dir / "claims.csv")

    category_counts: Counter[str] = Counter()
    users_with_history = 0
    users_missing_history = 0
    total_images = 0
    valid_images = 0
    invalid_images = 0
    errors: list[str] = []

    for idx, claim in enumerate(claims):
        category_counts[claim.claim_object] += 1
        if get_user_history(history_by_user, claim.user_id) is None:
            users_missing_history += 1
        else:
            users_with_history += 1

        req_count = len(get_evidence_requirements(requirements, claim.claim_object))
        if req_count == 0:
            errors.append(f"row {idx}: no evidence requirements found for {claim.claim_object}")

        results = validate_claim_images(claim.image_paths, dataset_dir)
        for result in results:
            total_images += 1
            if result.is_valid:
                valid_images += 1
            else:
                invalid_images += 1
                errors.append(f"row {idx} ({result.raw_path}): {result.error}")

    return DatasetValidationReport(
        split=split,
        claims_count=len(claims),
        users_with_history=users_with_history,
        users_missing_history=users_missing_history,
        evidence_rules_loaded=len(requirements),
        total_images=total_images,
        valid_images=valid_images,
        invalid_images=invalid_images,
        category_counts=dict(sorted(category_counts.items())),
        errors=tuple(errors),
    )
