"""Image path parsing, containment checks, and Pillow validation."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

from PIL import Image, UnidentifiedImageError

SUPPORTED_IMAGE_FORMATS: frozenset[str] = frozenset({"JPEG", "PNG", "WEBP", "AVIF"})


class ImagePathEscapeError(ValueError):
    """Raised when an image path attempts to escape the dataset directory."""


@dataclass(frozen=True)
class ImageValidationResult:
    """Result of validating a single submitted image path."""

    raw_path: str
    image_id: str
    resolved_path: Path | None
    exists: bool
    is_valid: bool
    format: str | None = None
    width: int | None = None
    height: int | None = None
    error: str | None = None


def parse_image_paths(raw_paths: str) -> list[str]:
    """Parse semicolon-separated image paths into a non-empty list."""
    if not isinstance(raw_paths, str) or not raw_paths.strip():
        raise ValueError("image_paths must be a non-empty string")
    parts = [part.strip() for part in raw_paths.split(";")]
    if any(not part for part in parts):
        raise ValueError(f"image_paths contains an empty segment: {raw_paths!r}")
    return parts


def extract_image_id(image_path: str) -> str:
    """Extract the image ID (filename stem) from a relative image path."""
    if not isinstance(image_path, str):
        raise ValueError("image_path must be a string")
    cleaned = image_path.strip().replace("\\", "/")
    if not cleaned or cleaned.endswith("/"):
        raise ValueError(f"Invalid image path: {image_path!r}")
    stem = PurePosixPath(cleaned).stem
    if not stem or stem in {".", ".."}:
        raise ValueError(f"Unable to extract image ID from path: {image_path!r}")
    return stem


def extract_image_ids(raw_paths: str) -> list[str]:
    """Extract image IDs in order from semicolon-separated image paths."""
    return [extract_image_id(path) for path in parse_image_paths(raw_paths)]


def resolve_image_path(raw_path: str, dataset_dir: Path) -> Path:
    """Resolve an image path safely inside dataset_dir."""
    if not isinstance(raw_path, str):
        raise ImagePathEscapeError("Image path must be a string")
    candidate = raw_path.strip()
    if not candidate or "\x00" in candidate:
        raise ImagePathEscapeError(f"Invalid image path: {raw_path!r}")

    win_path = PureWindowsPath(candidate)
    posix_path = PurePosixPath(candidate)
    if (
        candidate.startswith(("/", "\\"))
        or win_path.is_absolute()
        or bool(win_path.drive)
        or posix_path.is_absolute()
    ):
        raise ImagePathEscapeError(f"Absolute or rooted image path not allowed: {raw_path!r}")

    dataset_root = dataset_dir.resolve()
    resolved = (dataset_root / candidate).resolve()
    if resolved == dataset_root or not resolved.is_relative_to(dataset_root):
        raise ImagePathEscapeError(f"Image path escapes dataset directory: {raw_path!r}")
    return resolved


def validate_image(
    raw_path: str,
    dataset_dir: Path,
    supported_formats: Collection[str] = SUPPORTED_IMAGE_FORMATS,
) -> ImageValidationResult:
    """Validate existence, containment, readability, and format of an image."""
    try:
        image_id = extract_image_id(raw_path)
    except ValueError as exc:
        return ImageValidationResult(
            raw_path=raw_path,
            image_id="",
            resolved_path=None,
            exists=False,
            is_valid=False,
            error=str(exc),
        )

    try:
        resolved = resolve_image_path(raw_path, dataset_dir)
    except ImagePathEscapeError as exc:
        return ImageValidationResult(
            raw_path=raw_path,
            image_id=image_id,
            resolved_path=None,
            exists=False,
            is_valid=False,
            error=str(exc),
        )

    if not resolved.exists() or not resolved.is_file():
        return ImageValidationResult(
            raw_path=raw_path,
            image_id=image_id,
            resolved_path=resolved,
            exists=False,
            is_valid=False,
            error="Image file does not exist",
        )

    allowed = {fmt.upper() for fmt in supported_formats}
    try:
        # verify() checks container integrity; a second open decodes pixel data cleanly.
        with Image.open(resolved) as img:
            img.verify()
        with Image.open(resolved) as img:
            fmt = (img.format or "").upper()
            img.load()
            width, height = img.size
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        return ImageValidationResult(
            raw_path=raw_path,
            image_id=image_id,
            resolved_path=resolved,
            exists=True,
            is_valid=False,
            error=f"Unreadable or corrupt image: {exc}",
        )

    if fmt not in allowed:
        return ImageValidationResult(
            raw_path=raw_path,
            image_id=image_id,
            resolved_path=resolved,
            exists=True,
            is_valid=False,
            format=fmt or None,
            width=width,
            height=height,
            error=f"Unsupported image format: {fmt or 'unknown'}",
        )

    return ImageValidationResult(
        raw_path=raw_path,
        image_id=image_id,
        resolved_path=resolved,
        exists=True,
        is_valid=True,
        format=fmt,
        width=width,
        height=height,
    )


def validate_claim_images(
    raw_paths: str,
    dataset_dir: Path,
    supported_formats: Collection[str] = SUPPORTED_IMAGE_FORMATS,
) -> list[ImageValidationResult]:
    """Parse and validate all images for a claim row."""
    return [
        validate_image(path, dataset_dir, supported_formats=supported_formats)
        for path in parse_image_paths(raw_paths)
    ]
