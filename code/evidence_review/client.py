"""Model configuration, image preprocessing, error classification, and vision REST client."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageOps

SUPPORTED_PROVIDERS: tuple[str, ...] = ("gemini", "openai")
DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
}
DEFAULT_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai": "https://api.openai.com/v1",
}
MAX_ALLOWED_CONCURRENCY: int = 4
_TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_AUTH_HTTP_CODES: frozenset[int] = frozenset({401, 403})


class InferenceError(RuntimeError):
    """Base error raised when an inference request fails operationally."""


class NonRetryableAPIError(InferenceError):
    """Raised on non-retryable API or configuration errors (stops immediately)."""


class AuthenticationAPIError(NonRetryableAPIError):
    """Raised on authentication/authorization failures (HTTP 401/403 or missing credentials)."""


class MissingCredentialsError(AuthenticationAPIError):
    """Raised when no API key is configured for the selected vision provider."""


class TransientAPIError(InferenceError):
    """Raised on transient network, timeout, or rate-limit errors eligible for backoff."""

    def __init__(self, message: str, *, retry_after_seconds: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_seconds = retry_after_seconds


def load_env_file(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file into os.environ without overwriting."""
    if not env_path.is_file():
        return
    with open(env_path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]
            if key and val:
                os.environ.setdefault(key, val)


def _parse_env_bool(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes"}


@dataclass(frozen=True)
class EngineConfig:
    """Configurable vision model settings, execution bounds, and pricing assumptions."""

    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key: str | None = field(default=None, repr=False)
    api_base_url: str | None = None
    max_requests: int = 2
    temperature: float = 0.0
    max_output_tokens: int = 512
    timeout_seconds: float = 60.0
    max_image_side: int = 1280
    prompt_version: str = "v1"
    jpeg_quality: int = 88
    fix_orientation: bool = True
    max_concurrency: int = 1
    max_retries: int = 2
    initial_backoff_seconds: float = 1.0
    max_backoff_seconds: float = 16.0
    enable_second_pass: bool = False
    second_pass_max_requests: int = 0
    input_cost_per_1m_tokens: float | None = None
    output_cost_per_1m_tokens: float | None = None

    def __post_init__(self) -> None:
        if self.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"provider must be one of {SUPPORTED_PROVIDERS}, got {self.provider!r}")
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a non-empty string")
        if self.max_requests < 0:
            raise ValueError(f"max_requests must be >= 0, got {self.max_requests}")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")
        if self.max_output_tokens <= 0:
            raise ValueError("max_output_tokens must be > 0")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be > 0")
        if self.max_image_side <= 0:
            raise ValueError("max_image_side must be > 0")
        if not isinstance(self.prompt_version, str) or not self.prompt_version.strip():
            raise ValueError("prompt_version must be a non-empty string")
        if not (1 <= self.jpeg_quality <= 95):
            raise ValueError(f"jpeg_quality must be between 1 and 95, got {self.jpeg_quality}")
        if not (1 <= self.max_concurrency <= MAX_ALLOWED_CONCURRENCY):
            raise ValueError(
                f"max_concurrency must be between 1 and {MAX_ALLOWED_CONCURRENCY}, got {self.max_concurrency}"
            )
        if not (0 <= self.max_retries <= 5):
            raise ValueError(f"max_retries must be between 0 and 5, got {self.max_retries}")
        if self.initial_backoff_seconds < 0.0:
            raise ValueError("initial_backoff_seconds must be >= 0.0")
        if self.max_backoff_seconds < self.initial_backoff_seconds:
            raise ValueError("max_backoff_seconds must be >= initial_backoff_seconds")
        if self.second_pass_max_requests < 0:
            raise ValueError("second_pass_max_requests must be >= 0")
        if self.input_cost_per_1m_tokens is not None and self.input_cost_per_1m_tokens < 0.0:
            raise ValueError("input_cost_per_1m_tokens must be >= 0.0")
        if self.output_cost_per_1m_tokens is not None and self.output_cost_per_1m_tokens < 0.0:
            raise ValueError("output_cost_per_1m_tokens must be >= 0.0")

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        max_requests: int | None = None,
        temperature: float | None = None,
        api_base_url: str | None = None,
        timeout_seconds: float | None = None,
        max_concurrency: int | None = None,
        max_retries: int | None = None,
        max_image_side: int | None = None,
        jpeg_quality: int | None = None,
        enable_second_pass: bool | None = None,
        second_pass_max_requests: int | None = None,
        input_cost_per_1m_tokens: float | None = None,
        output_cost_per_1m_tokens: float | None = None,
        env_paths: Sequence[Path] = (),
    ) -> EngineConfig:
        """Resolve EngineConfig from optional .env files, environment variables, and overrides."""
        for env_path in env_paths:
            load_env_file(env_path)

        gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        openai_key = os.environ.get("OPENAI_API_KEY")

        resolved_provider = (provider or os.environ.get("EVIDENCE_PROVIDER") or "").strip().lower()
        if not resolved_provider:
            if gemini_key:
                resolved_provider = "gemini"
            elif openai_key:
                resolved_provider = "openai"
            else:
                resolved_provider = "gemini"

        if resolved_provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported provider: {resolved_provider!r}")

        resolved_model = (
            model
            or os.environ.get("EVIDENCE_MODEL")
            or DEFAULT_MODELS[resolved_provider]
        ).strip()

        resolved_key = gemini_key if resolved_provider == "gemini" else openai_key

        if max_requests is not None:
            resolved_budget = max_requests
        elif env_budget := os.environ.get("EVIDENCE_MAX_REQUESTS"):
            resolved_budget = int(env_budget)
        else:
            resolved_budget = 2

        resolved_temp = (
            temperature
            if temperature is not None
            else float(os.environ.get("EVIDENCE_TEMPERATURE", "0.0"))
        )
        resolved_base = api_base_url or os.environ.get("EVIDENCE_API_BASE_URL") or None
        resolved_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.environ.get("EVIDENCE_TIMEOUT_SECONDS", "60.0"))
        )
        resolved_concurrency = (
            max_concurrency
            if max_concurrency is not None
            else int(os.environ.get("EVIDENCE_MAX_CONCURRENCY", "1"))
        )
        resolved_retries = (
            max_retries
            if max_retries is not None
            else int(os.environ.get("EVIDENCE_MAX_RETRIES", "2"))
        )
        resolved_side = (
            max_image_side
            if max_image_side is not None
            else int(os.environ.get("EVIDENCE_MAX_IMAGE_SIDE", "1280"))
        )
        resolved_quality = (
            jpeg_quality
            if jpeg_quality is not None
            else int(os.environ.get("EVIDENCE_JPEG_QUALITY", "88"))
        )
        resolved_second_pass = (
            enable_second_pass
            if enable_second_pass is not None
            else _parse_env_bool(os.environ.get("EVIDENCE_ENABLE_SECOND_PASS", "false"))
        )
        resolved_second_pass_budget = (
            second_pass_max_requests
            if second_pass_max_requests is not None
            else int(os.environ.get("EVIDENCE_SECOND_PASS_MAX_REQUESTS", "0"))
        )
        resolved_in_cost = (
            input_cost_per_1m_tokens
            if input_cost_per_1m_tokens is not None
            else (
                float(val)
                if (val := os.environ.get("EVIDENCE_INPUT_COST_PER_1M"))
                else None
            )
        )
        resolved_out_cost = (
            output_cost_per_1m_tokens
            if output_cost_per_1m_tokens is not None
            else (
                float(val)
                if (val := os.environ.get("EVIDENCE_OUTPUT_COST_PER_1M"))
                else None
            )
        )

        return cls(
            provider=resolved_provider,
            model=resolved_model,
            api_key=resolved_key,
            api_base_url=resolved_base,
            max_requests=resolved_budget,
            temperature=resolved_temp,
            timeout_seconds=resolved_timeout,
            max_image_side=resolved_side,
            jpeg_quality=resolved_quality,
            max_concurrency=resolved_concurrency,
            max_retries=resolved_retries,
            enable_second_pass=resolved_second_pass,
            second_pass_max_requests=resolved_second_pass_budget,
            input_cost_per_1m_tokens=resolved_in_cost,
            output_cost_per_1m_tokens=resolved_out_cost,
        )


@dataclass(frozen=True)
class EncodedImage:
    """In-memory JPEG-normalized image payload ready for multimodal inference."""

    image_id: str
    mime_type: str
    data: bytes = field(repr=False)
    width: int
    height: int


def encode_image_for_model(
    image_path: Path,
    image_id: str,
    max_side: int = 1280,
    *,
    jpeg_quality: int = 88,
    fix_orientation: bool = True,
) -> EncodedImage:
    """Decode an image, apply EXIF orientation correction, resize proportionally, and encode JPEG."""
    with Image.open(image_path) as img:
        oriented = ImageOps.exif_transpose(img) if fix_orientation else img
        normalized = oriented.convert("RGB")
        width, height = normalized.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / longest
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            normalized = normalized.resize(new_size, Image.Resampling.LANCZOS)
            width, height = normalized.size
        buffer = BytesIO()
        # Use 4:4:4 sampling at high quality to retain fine scratches, cracks, and text edges.
        subsampling = 0 if jpeg_quality >= 85 else -1
        normalized.save(
            buffer,
            format="JPEG",
            quality=jpeg_quality,
            subsampling=subsampling,
            optimize=True,
        )
        return EncodedImage(
            image_id=image_id,
            mime_type="image/jpeg",
            data=buffer.getvalue(),
            width=width,
            height=height,
        )


@dataclass(frozen=True)
class ModelResponse:
    """Raw text response and token usage returned by a vision model call."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""


class VisionModelClient(Protocol):
    """Protocol for multimodal vision model clients (real HTTP or test mock)."""

    def generate(
        self,
        prompt: str,
        images: Sequence[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        ...


def _parse_retry_after(headers: object) -> float | None:
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = headers.get("Retry-After")
    if not raw:
        return None
    try:
        value = float(str(raw).strip())
        return value if value >= 0.0 else None
    except ValueError:
        return None


class HttpVisionClient:
    """Zero-dependency stdlib REST client supporting Gemini and OpenAI vision APIs."""

    def generate(
        self,
        prompt: str,
        images: Sequence[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        if not config.api_key:
            key_hint = "GEMINI_API_KEY" if config.provider == "gemini" else "OPENAI_API_KEY"
            raise MissingCredentialsError(
                f"Missing API credentials for provider '{config.provider}'. Set {key_hint} in environment."
            )

        base_url = (config.api_base_url or DEFAULT_BASE_URLS[config.provider]).rstrip("/")
        if config.provider == "gemini":
            return self._call_gemini(base_url, prompt, images, config)
        return self._call_openai(base_url, prompt, images, config)

    def _post_json(
        self,
        url: str,
        headers: dict[str, str],
        body: dict[str, object],
        timeout: float,
    ) -> dict[str, object]:
        payload = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in _AUTH_HTTP_CODES:
                raise AuthenticationAPIError(f"Vision API auth HTTP {exc.code}: {detail}") from exc
            if exc.code in _TRANSIENT_HTTP_CODES:
                raise TransientAPIError(
                    f"Vision API transient HTTP {exc.code}: {detail}",
                    retry_after_seconds=_parse_retry_after(exc.headers),
                ) from exc
            raise NonRetryableAPIError(f"Vision API HTTP {exc.code}: {detail}") from exc
        except (TimeoutError, urllib.error.URLError) as exc:
            reason = exc.reason if isinstance(exc, urllib.error.URLError) else exc
            raise TransientAPIError(f"Vision API transient network error: {reason}") from exc

    def _call_gemini(
        self,
        base_url: str,
        prompt: str,
        images: Sequence[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        parts: list[dict[str, object]] = []
        for img in images:
            parts.append({"text": f"Image ID: {img.image_id}"})
            parts.append(
                {
                    "inline_data": {
                        "mime_type": img.mime_type,
                        "data": base64.b64encode(img.data).decode("ascii"),
                    }
                }
            )
        parts.append({"text": prompt})

        url = f"{base_url}/models/{config.model}:generateContent"
        raw = self._post_json(
            url=url,
            headers={"x-goog-api-key": str(config.api_key)},
            body={
                "contents": [{"parts": parts}],
                "generationConfig": {
                    "temperature": config.temperature,
                    "maxOutputTokens": config.max_output_tokens,
                    "responseMimeType": "application/json",
                },
            },
            timeout=config.timeout_seconds,
        )

        candidates = raw.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise NonRetryableAPIError(f"Gemini response returned no candidates: {raw!r}")
        content = candidates[0].get("content", {})
        resp_parts = content.get("parts", [])
        text = "".join(
            part.get("text", "")
            for part in resp_parts
            if isinstance(part, dict)
        ).strip()
        usage = raw.get("usageMetadata", {})
        return ModelResponse(
            text=text,
            input_tokens=int(usage.get("promptTokenCount", 0) or 0),
            output_tokens=int(usage.get("candidatesTokenCount", 0) or 0),
            model=config.model,
        )

    def _call_openai(
        self,
        base_url: str,
        prompt: str,
        images: Sequence[EncodedImage],
        config: EngineConfig,
    ) -> ModelResponse:
        content: list[dict[str, object]] = []
        for img in images:
            b64 = base64.b64encode(img.data).decode("ascii")
            content.append({"type": "text", "text": f"Image ID: {img.image_id}"})
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{img.mime_type};base64,{b64}"},
                }
            )
        content.append({"type": "text", "text": prompt})

        url = f"{base_url}/chat/completions"
        raw = self._post_json(
            url=url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            body={
                "model": config.model,
                "temperature": config.temperature,
                "max_tokens": config.max_output_tokens,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": content}],
            },
            timeout=config.timeout_seconds,
        )

        choices = raw.get("choices")
        if not isinstance(choices, list) or not choices:
            raise NonRetryableAPIError(f"OpenAI response returned no choices: {raw!r}")
        message = choices[0].get("message", {})
        text = str(message.get("content", "")).strip()
        usage = raw.get("usage", {})
        return ModelResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(raw.get("model", config.model)),
        )
