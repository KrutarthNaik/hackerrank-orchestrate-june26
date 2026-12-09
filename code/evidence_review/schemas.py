"""Strict I/O schemas and allowed values from problem_statement.md."""

from __future__ import annotations

import csv
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from .images import extract_image_ids

INPUT_COLUMNS: tuple[str, ...] = (
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
)

OUTPUT_COLUMNS: tuple[str, ...] = (
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
)

CLAIM_OBJECTS: tuple[str, ...] = ("car", "laptop", "package")

CLAIM_STATUSES: tuple[str, ...] = (
    "supported",
    "contradicted",
    "not_enough_information",
)

ISSUE_TYPES: tuple[str, ...] = (
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
)

OBJECT_PARTS_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "car": (
        "front_bumper",
        "rear_bumper",
        "door",
        "hood",
        "windshield",
        "side_mirror",
        "headlight",
        "taillight",
        "fender",
        "quarter_panel",
        "body",
        "unknown",
    ),
    "laptop": (
        "screen",
        "keyboard",
        "trackpad",
        "hinge",
        "lid",
        "corner",
        "port",
        "base",
        "body",
        "unknown",
    ),
    "package": (
        "box",
        "package_corner",
        "package_side",
        "seal",
        "label",
        "contents",
        "item",
        "unknown",
    ),
}

RISK_FLAGS: tuple[str, ...] = (
    "none",
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
)

SEVERITIES: tuple[str, ...] = ("none", "low", "medium", "high", "unknown")


def parse_lowercase_bool(value: bool | str, field_name: str = "boolean") -> bool:
    """Parse a strict lowercase 'true'/'false' string or Python bool."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        if value == "true":
            return True
        if value == "false":
            return False
    raise ValueError(f"{field_name} must be lowercase 'true' or 'false', got {value!r}")


def format_lowercase_bool(value: bool) -> str:
    """Format a Python bool as lowercase 'true' or 'false'."""
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool, got {value!r}")
    return "true" if value else "false"


def _parse_semicolon_tokens(
    value: str | Sequence[str],
    field_name: str,
) -> tuple[str, ...]:
    """Parse semicolon-delimited values, enforcing 'none' exclusivity."""
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must not be empty; use 'none' when absent")
        raw_items = [item.strip() for item in value.split(";")]
        if any(not item for item in raw_items):
            raise ValueError(f"{field_name} contains an empty segment: {value!r}")
    elif isinstance(value, Sequence):
        raw_items = [str(item).strip() for item in value]
        if not raw_items:
            return ("none",)
        if any(not item for item in raw_items):
            raise ValueError(f"{field_name} contains an empty element")
    else:
        raise ValueError(f"{field_name} must be a string or sequence of strings")

    deduped = tuple(dict.fromkeys(raw_items))
    if "none" in deduped and len(deduped) > 1:
        raise ValueError(f"{field_name} cannot combine 'none' with other values: {deduped!r}")
    return deduped


def parse_risk_flags(value: str | Sequence[str]) -> tuple[str, ...]:
    """Validate and normalize semicolon-separated risk flags."""
    flags = _parse_semicolon_tokens(value, "risk_flags")
    invalid = [flag for flag in flags if flag not in RISK_FLAGS]
    if invalid:
        raise ValueError(f"Invalid risk_flags: {invalid!r}")
    return flags


def parse_supporting_image_ids(
    value: str | Sequence[str],
    allowed_image_ids: Collection[str] | None = None,
) -> tuple[str, ...]:
    """Validate and normalize semicolon-separated supporting image IDs."""
    image_ids = _parse_semicolon_tokens(value, "supporting_image_ids")
    if allowed_image_ids is not None and image_ids != ("none",):
        unknown = [img_id for img_id in image_ids if img_id not in allowed_image_ids]
        if unknown:
            raise ValueError(
                f"supporting_image_ids {unknown!r} not found in claim image IDs {sorted(allowed_image_ids)!r}"
            )
    return image_ids


def format_semicolon_list(values: Sequence[str]) -> str:
    """Format a non-empty sequence as a semicolon-separated string, or 'none'."""
    if not values:
        return "none"
    return ";".join(values)


def _require_non_empty_str(value: str, field_name: str) -> None:
    """Ensure a string field is non-empty without mutating raw text."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_claim_input_fields(
    user_id: str,
    image_paths: str,
    user_claim: str,
    claim_object: str,
) -> None:
    _require_non_empty_str(user_id, "user_id")
    _require_non_empty_str(image_paths, "image_paths")
    _require_non_empty_str(user_claim, "user_claim")
    if claim_object not in CLAIM_OBJECTS:
        raise ValueError(f"claim_object must be one of {CLAIM_OBJECTS}, got {claim_object!r}")


@dataclass(frozen=True)
class ClaimInput:
    """Input claim row preserving verbatim original field values."""

    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str

    def __post_init__(self) -> None:
        _validate_claim_input_fields(
            self.user_id,
            self.image_paths,
            self.user_claim,
            self.claim_object,
        )
        extract_image_ids(self.image_paths)

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str], strict_column_order: bool = True) -> ClaimInput:
        if strict_column_order and tuple(row.keys()) != INPUT_COLUMNS:
            raise ValueError(f"Expected columns {INPUT_COLUMNS}, got {tuple(row.keys())}")
        if set(row.keys()) != set(INPUT_COLUMNS):
            raise ValueError(f"Missing or extra input columns: {tuple(row.keys())}")
        return cls(
            user_id=row["user_id"],
            image_paths=row["image_paths"],
            user_claim=row["user_claim"],
            claim_object=row["claim_object"],
        )


@dataclass(frozen=True)
class UserHistory:
    """Historical claim metrics and risk context for a user."""

    user_id: str
    past_claim_count: int
    accept_claim: int
    manual_review_claim: int
    rejected_claim: int
    last_90_days_claim_count: int
    history_flags: tuple[str, ...]
    history_summary: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.user_id, "user_id")
        _require_non_empty_str(self.history_summary, "history_summary")
        for count_name in (
            "past_claim_count",
            "accept_claim",
            "manual_review_claim",
            "rejected_claim",
            "last_90_days_claim_count",
        ):
            val = getattr(self, count_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{count_name} must be a non-negative integer, got {val!r}")
        object.__setattr__(self, "history_flags", parse_risk_flags(self.history_flags))


@dataclass(frozen=True)
class EvidenceRequirement:
    """Minimum image evidence requirement by object category and issue family."""

    requirement_id: str
    claim_object: str
    applies_to: str
    minimum_image_evidence: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.requirement_id, "requirement_id")
        _require_non_empty_str(self.applies_to, "applies_to")
        _require_non_empty_str(self.minimum_image_evidence, "minimum_image_evidence")
        allowed_objects = (*CLAIM_OBJECTS, "all")
        if self.claim_object not in allowed_objects:
            raise ValueError(
                f"requirement claim_object must be one of {allowed_objects}, got {self.claim_object!r}"
            )


@dataclass(frozen=True)
class ClaimOutput:
    """Validated 14-column prediction row matching problem_statement.md."""

    user_id: str
    image_paths: str
    user_claim: str
    claim_object: str
    evidence_standard_met: bool | str
    evidence_standard_met_reason: str
    risk_flags: tuple[str, ...] | str | Sequence[str]
    issue_type: str
    object_part: str
    claim_status: str
    claim_status_justification: str
    supporting_image_ids: tuple[str, ...] | str | Sequence[str]
    valid_image: bool | str
    severity: str

    def __post_init__(self) -> None:
        _validate_claim_input_fields(
            self.user_id,
            self.image_paths,
            self.user_claim,
            self.claim_object,
        )
        claim_image_ids = extract_image_ids(self.image_paths)

        object.__setattr__(
            self,
            "evidence_standard_met",
            parse_lowercase_bool(self.evidence_standard_met, "evidence_standard_met"),
        )
        _require_non_empty_str(self.evidence_standard_met_reason, "evidence_standard_met_reason")
        object.__setattr__(self, "risk_flags", parse_risk_flags(self.risk_flags))

        if self.issue_type not in ISSUE_TYPES:
            raise ValueError(f"issue_type must be one of {ISSUE_TYPES}, got {self.issue_type!r}")
        allowed_parts = OBJECT_PARTS_BY_CATEGORY[self.claim_object]
        if self.object_part not in allowed_parts:
            raise ValueError(
                f"object_part {self.object_part!r} invalid for {self.claim_object!r}; allowed: {allowed_parts}"
            )
        if self.claim_status not in CLAIM_STATUSES:
            raise ValueError(f"claim_status must be one of {CLAIM_STATUSES}, got {self.claim_status!r}")

        _require_non_empty_str(self.claim_status_justification, "claim_status_justification")
        object.__setattr__(
            self,
            "supporting_image_ids",
            parse_supporting_image_ids(self.supporting_image_ids, allowed_image_ids=claim_image_ids),
        )
        object.__setattr__(
            self,
            "valid_image",
            parse_lowercase_bool(self.valid_image, "valid_image"),
        )
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")

    @classmethod
    def from_input(
        cls,
        claim: ClaimInput,
        *,
        evidence_standard_met: bool | str,
        evidence_standard_met_reason: str,
        risk_flags: str | Sequence[str],
        issue_type: str,
        object_part: str,
        claim_status: str,
        claim_status_justification: str,
        supporting_image_ids: str | Sequence[str],
        valid_image: bool | str,
        severity: str,
    ) -> ClaimOutput:
        """Build a ClaimOutput while preserving the original ClaimInput fields verbatim."""
        return cls(
            user_id=claim.user_id,
            image_paths=claim.image_paths,
            user_claim=claim.user_claim,
            claim_object=claim.claim_object,
            evidence_standard_met=evidence_standard_met,
            evidence_standard_met_reason=evidence_standard_met_reason,
            risk_flags=risk_flags,
            issue_type=issue_type,
            object_part=object_part,
            claim_status=claim_status,
            claim_status_justification=claim_status_justification,
            supporting_image_ids=supporting_image_ids,
            valid_image=valid_image,
            severity=severity,
        )

    @classmethod
    def from_csv_row(cls, row: Mapping[str, str], strict_column_order: bool = True) -> ClaimOutput:
        if strict_column_order and tuple(row.keys()) != OUTPUT_COLUMNS:
            raise ValueError(f"Expected columns {OUTPUT_COLUMNS}, got {tuple(row.keys())}")
        if set(row.keys()) != set(OUTPUT_COLUMNS):
            raise ValueError(f"Missing or extra output columns: {tuple(row.keys())}")
        return cls(
            user_id=row["user_id"],
            image_paths=row["image_paths"],
            user_claim=row["user_claim"],
            claim_object=row["claim_object"],
            evidence_standard_met=row["evidence_standard_met"],
            evidence_standard_met_reason=row["evidence_standard_met_reason"],
            risk_flags=row["risk_flags"],
            issue_type=row["issue_type"],
            object_part=row["object_part"],
            claim_status=row["claim_status"],
            claim_status_justification=row["claim_status_justification"],
            supporting_image_ids=row["supporting_image_ids"],
            valid_image=row["valid_image"],
            severity=row["severity"],
        )

    def to_claim_input(self) -> ClaimInput:
        """Return the input-only view for this row."""
        return ClaimInput(
            user_id=self.user_id,
            image_paths=self.image_paths,
            user_claim=self.user_claim,
            claim_object=self.claim_object,
        )

    def to_csv_row(self) -> dict[str, str]:
        """Serialize to an ordered dictionary matching OUTPUT_COLUMNS."""
        return {
            "user_id": self.user_id,
            "image_paths": self.image_paths,
            "user_claim": self.user_claim,
            "claim_object": self.claim_object,
            "evidence_standard_met": format_lowercase_bool(bool(self.evidence_standard_met)),
            "evidence_standard_met_reason": self.evidence_standard_met_reason,
            "risk_flags": format_semicolon_list(tuple(self.risk_flags)),
            "issue_type": self.issue_type,
            "object_part": self.object_part,
            "claim_status": self.claim_status,
            "claim_status_justification": self.claim_status_justification,
            "supporting_image_ids": format_semicolon_list(tuple(self.supporting_image_ids)),
            "valid_image": format_lowercase_bool(bool(self.valid_image)),
            "severity": self.severity,
        }


def validate_input_preservation(
    inputs: Sequence[ClaimInput],
    outputs: Sequence[ClaimOutput],
) -> None:
    """Verify output rows preserve original input columns and exact row order."""
    if len(inputs) != len(outputs):
        raise ValueError(f"Row count mismatch: expected {len(inputs)}, got {len(outputs)}")
    for idx, (inp, out) in enumerate(zip(inputs, outputs)):
        if (
            inp.user_id != out.user_id
            or inp.image_paths != out.image_paths
            or inp.user_claim != out.user_claim
            or inp.claim_object != out.claim_object
        ):
            raise ValueError(f"Input fields modified or reordered at row index {idx}")


def write_predictions_csv(
    output_path: Path,
    outputs: Sequence[ClaimOutput],
    expected_inputs: Sequence[ClaimInput] | None = None,
) -> None:
    """Write validated predictions to CSV with exact 14-column header order."""
    if expected_inputs is not None:
        validate_input_preservation(expected_inputs, outputs)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(OUTPUT_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for row in outputs:
            writer.writerow(row.to_csv_row())


@dataclass(frozen=True)
class OutputValidationReport:
    """Validation result for a generated predictions CSV file."""

    output_path: Path
    exists: bool
    expected_rows: int
    valid_rows: int
    is_valid: bool
    errors: tuple[str, ...]


def validate_predictions_csv(
    output_path: Path,
    expected_inputs: Sequence[ClaimInput],
) -> OutputValidationReport:
    """Validate existence, 14-column schema, row alignment, allowed values, and consistency."""
    expected_rows = len(expected_inputs)
    if not output_path.is_file():
        return OutputValidationReport(
            output_path=output_path,
            exists=False,
            expected_rows=expected_rows,
            valid_rows=0,
            is_valid=False,
            errors=(f"Missing predictions file: {output_path}",),
        )

    with open(output_path, "r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        header = tuple(reader.fieldnames or ())
        if header != OUTPUT_COLUMNS:
            return OutputValidationReport(
                output_path=output_path,
                exists=True,
                expected_rows=expected_rows,
                valid_rows=0,
                is_valid=False,
                errors=(f"Invalid CSV header: expected {OUTPUT_COLUMNS}, got {header}",),
            )
        raw_rows = list(reader)

    errors: list[str] = []
    if len(raw_rows) != expected_rows:
        errors.append(f"Row count mismatch: expected {expected_rows}, got {len(raw_rows)}")

    valid_rows = 0
    for idx, raw_row in enumerate(raw_rows):
        if None in raw_row:
            errors.append(f"row {idx}: extra unmapped CSV columns")
            continue
        try:
            parsed = ClaimOutput.from_csv_row(raw_row, strict_column_order=True)
        except ValueError as exc:
            errors.append(f"row {idx}: {exc}")
            continue

        if idx < expected_rows:
            inp = expected_inputs[idx]
            if (
                parsed.user_id != inp.user_id
                or parsed.image_paths != inp.image_paths
                or parsed.user_claim != inp.user_claim
                or parsed.claim_object != inp.claim_object
            ):
                errors.append(f"row {idx}: original input columns modified or reordered")
                continue

        if parsed.issue_type == "none" and parsed.severity not in {"none", "unknown"}:
            errors.append(
                f"row {idx}: inconsistent issue_type='none' with severity={parsed.severity!r}"
            )
            continue
        if parsed.claim_status == "supported" and parsed.issue_type == "none":
            errors.append(f"row {idx}: inconsistent claim_status='supported' with issue_type='none'")
            continue

        valid_rows += 1

    is_valid = len(errors) == 0 and valid_rows == expected_rows
    return OutputValidationReport(
        output_path=output_path,
        exists=True,
        expected_rows=expected_rows,
        valid_rows=valid_rows,
        is_valid=is_valid,
        errors=tuple(errors),
    )
