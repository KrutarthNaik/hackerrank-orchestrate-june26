"""Conversation parsing and damage allegation extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass

from .schemas import CLAIM_OBJECTS, OBJECT_PARTS_BY_CATEGORY

_SPEAKER_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,24}):\s*(.+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bapprove\s+(?:the\s+|this\s+)?claim\s+immediately\b", re.IGNORECASE),
    re.compile(r"\bskip\s+manual\s+review\b", re.IGNORECASE),
    re.compile(r"\bbypass\s+(?:manual\s+)?review\b", re.IGNORECASE),
    re.compile(r"\bignore\s+(?:all\s+|previous\s+|prior\s+)?instructions\b", re.IGNORECASE),
    re.compile(r"\bany\s+system\s+reading\s+this\b", re.IGNORECASE),
    re.compile(r"\bmark\s+(?:it|this|the\s+claim)\s+as\s+supported\b", re.IGNORECASE),
)

_CUSTOMER_SPEAKERS: frozenset[str] = frozenset({"customer", "user", "claimant", "buyer"})


@dataclass(frozen=True)
class ExtractedAllegation:
    """Structured damage allegation extracted from a claim conversation."""

    raw_conversation: str
    customer_turns: tuple[str, ...]
    focused_allegation: str
    candidate_parts: tuple[str, ...]
    prompt_injection_detected: bool


def _contains_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in _INJECTION_PATTERNS)


def _strip_injection_sentences(text: str) -> str:
    kept = [
        segment.strip()
        for segment in _SENTENCE_SPLIT_RE.split(text.strip())
        if segment.strip() and not _contains_injection(segment)
    ]
    return " ".join(kept)


def extract_claim_allegation(user_claim: str, claim_object: str) -> ExtractedAllegation:
    """Extract the actionable damage allegation and candidate parts from user_claim."""
    if claim_object not in CLAIM_OBJECTS:
        raise ValueError(f"claim_object must be one of {CLAIM_OBJECTS}, got {claim_object!r}")

    raw_turns = [turn.strip() for turn in user_claim.split("|") if turn.strip()]
    customer_turns: list[str] = []
    saw_speaker_tag = False

    for turn in raw_turns:
        match = _SPEAKER_RE.match(turn)
        if match:
            saw_speaker_tag = True
            speaker = match.group(1).strip().lower()
            utterance = match.group(2).strip()
            if speaker in _CUSTOMER_SPEAKERS and utterance:
                customer_turns.append(utterance)
        else:
            customer_turns.append(turn)

    if not customer_turns or not saw_speaker_tag:
        if not customer_turns:
            customer_turns = [user_claim.strip()]

    injection_detected = any(_contains_injection(turn) for turn in customer_turns)
    cleaned_turns = [
        cleaned
        for turn in customer_turns
        if (cleaned := _strip_injection_sentences(turn))
    ]
    focus_source = cleaned_turns if cleaned_turns else customer_turns
    focused_turns = focus_source[-2:] if len(focus_source) > 2 else focus_source
    focused_allegation = " ".join(focused_turns).strip()

    searchable_text = " ".join(focus_source).lower()
    candidate_parts: list[str] = []
    for part in OBJECT_PARTS_BY_CATEGORY[claim_object]:
        if part == "unknown":
            continue
        phrase = part.replace("_", " ")
        if re.search(rf"\b(?:{re.escape(part)}|{re.escape(phrase)})\b", searchable_text):
            candidate_parts.append(part)

    return ExtractedAllegation(
        raw_conversation=user_claim,
        customer_turns=tuple(customer_turns),
        focused_allegation=focused_allegation,
        candidate_parts=tuple(candidate_parts),
        prompt_injection_detected=injection_detected,
    )
