"""Persistent SQLite inference cache and JSONL checkpoint/resume store."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .client import EngineConfig
from .images import ImageValidationResult
from .prompting import SECOND_PASS_PROMPT_VERSION
from .schemas import ClaimInput, ClaimOutput, EvidenceRequirement, UserHistory


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def build_inference_cache_key(
    *,
    claim: ClaimInput,
    validations: Sequence[ImageValidationResult],
    user_history: UserHistory | None,
    requirements: Sequence[EvidenceRequirement],
    config: EngineConfig,
    stage: str = "primary",
    first_pass: ClaimOutput | None = None,
) -> str:
    """Derive a deterministic SHA-256 cache key excluding secrets and transient settings."""
    prompt_ver = (
        config.prompt_version
        if stage == "primary"
        else f"{config.prompt_version}:{SECOND_PASS_PROMPT_VERSION}"
    )
    image_entries = [
        {
            "image_id": res.image_id,
            "raw_path": res.raw_path,
            "is_valid": res.is_valid,
            "sha256": (
                compute_file_sha256(res.resolved_path)
                if res.is_valid and res.resolved_path is not None
                else None
            ),
        }
        for res in validations
    ]
    history_payload = (
        None
        if user_history is None
        else {
            "user_id": user_history.user_id,
            "past_claim_count": user_history.past_claim_count,
            "accept_claim": user_history.accept_claim,
            "manual_review_claim": user_history.manual_review_claim,
            "rejected_claim": user_history.rejected_claim,
            "last_90_days_claim_count": user_history.last_90_days_claim_count,
            "history_flags": list(user_history.history_flags),
            "history_summary": user_history.history_summary,
        }
    )
    req_payload = [
        [req.requirement_id, req.claim_object, req.applies_to, req.minimum_image_evidence]
        for req in requirements
    ]
    payload = {
        "stage": stage,
        "prompt_version": prompt_ver,
        "model_config": {
            "provider": config.provider,
            "model": config.model,
            "temperature": config.temperature,
            "max_output_tokens": config.max_output_tokens,
            "max_image_side": config.max_image_side,
            "jpeg_quality": config.jpeg_quality,
            "fix_orientation": config.fix_orientation,
        },
        "claim": {
            "claim_object": claim.claim_object,
            "user_claim": claim.user_claim,
            "image_paths": claim.image_paths,
        },
        "images": image_entries,
        "user_history": history_payload,
        "requirements": req_payload,
        "first_pass": first_pass.to_csv_row() if first_pass is not None else None,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CachedInference:
    """Cached ClaimOutput and historical token counts for observability."""

    output: ClaimOutput
    input_tokens: int
    output_tokens: int


class InferenceCache:
    """Thread-safe local SQLite store for validated multimodal inference outputs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS inference_cache (
                    cache_key TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    output_json TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL
                )
                """
            )
            self._conn.commit()

    def get(self, cache_key: str, claim: ClaimInput) -> CachedInference | None:
        """Retrieve and validate a cached prediction matching claim input fields."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT output_json, input_tokens, output_tokens
                FROM inference_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None

        output_dict = json.loads(row[0])
        # Ensure original claim fields (including user_id) match the current request row.
        output_dict["user_id"] = claim.user_id
        output_dict["image_paths"] = claim.image_paths
        output_dict["user_claim"] = claim.user_claim
        output_dict["claim_object"] = claim.claim_object
        output = ClaimOutput.from_csv_row(output_dict, strict_column_order=True)
        return CachedInference(
            output=output,
            input_tokens=int(row[1]),
            output_tokens=int(row[2]),
        )

    def put(
        self,
        cache_key: str,
        output: ClaimOutput,
        config: EngineConfig,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> None:
        """Persist a validated prediction without storing any credentials."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        serialized = json.dumps(output.to_csv_row(), ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO inference_cache (
                    cache_key, created_at, provider, model, prompt_version,
                    output_json, input_tokens, output_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    now,
                    config.provider,
                    config.model,
                    config.prompt_version,
                    serialized,
                    int(input_tokens),
                    int(output_tokens),
                ),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> InferenceCache:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


def claim_fingerprint(row_index: int, claim: ClaimInput) -> str:
    """Compute a deterministic fingerprint for a row index and input claim."""
    payload = [
        row_index,
        claim.user_id,
        claim.image_paths,
        claim.user_claim,
        claim.claim_object,
    ]
    return hashlib.sha256(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


class CheckpointStore:
    """Thread-safe append-only JSONL checkpoint log for resumable batch runs."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self._lock = threading.Lock()

    def load_completed(self, claims: Sequence[ClaimInput]) -> dict[int, ClaimOutput]:
        """Load valid completed rows matching current claims and indices."""
        if not self.checkpoint_path.is_file():
            return {}
        completed: dict[int, ClaimOutput] = {}
        with open(self.checkpoint_path, "r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    entry = json.loads(line)
                    idx = int(entry["row_index"])
                    if not (0 <= idx < len(claims)):
                        continue
                    if entry.get("fingerprint") != claim_fingerprint(idx, claims[idx]):
                        continue
                    completed[idx] = ClaimOutput.from_csv_row(
                        entry["row"],
                        strict_column_order=True,
                    )
                except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                    # Ignore truncated or stale lines safely.
                    continue
        return completed

    def record(self, row_index: int, claim: ClaimInput, output: ClaimOutput) -> None:
        """Append one completed claim row atomically to the checkpoint file."""
        record_line = json.dumps(
            {
                "row_index": row_index,
                "fingerprint": claim_fingerprint(row_index, claim),
                "row": output.to_csv_row(),
            },
            ensure_ascii=False,
        )
        with self._lock:
            self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.checkpoint_path, "a", encoding="utf-8", newline="\n") as handle:
                handle.write(record_line + "\n")
                handle.flush()
