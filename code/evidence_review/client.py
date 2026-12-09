"""Model configuration, in-memory image encoding, and lightweight vision REST client."""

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


class MissingCredentialsError(RuntimeError):
    """Raised when no API key is configured for the selected vision provider."""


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


@dataclass(frozen=True)
class EngineConfig:
    """Configurable vision model settings and request budget."""

    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key: str | None = field(default=None, repr=False)
    api_base_url: str | None = None
    max_requests: int = 2
    temperature: float = 0.0
    max_output_tokens: int = 512
    timeout_seconds: float = 60.0
    max_image_side: int = 1280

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
        if self.max_image_side <= 0:
            raise ValueError("max_image_side must be > 0")

    @classmethod
    def from_env(
        cls,
        *,
        provider: str | None = None,
        model: str | None = None,
        max_requests: int | None = None,
        temperature: float | None = None,
        api_base_url: str | None = None,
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

        return cls(
            provider=resolved_provider,
            model=resolved_model,
            api_key=resolved_key,
            api_base_url=resolved_base,
            max_requests=resolved_budget,
            temperature=resolved_temp,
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
) -> EncodedImage:
    """Decode an image (JPEG/PNG/WEBP/AVIF), resize if oversized, and encode as JPEG bytes."""
    with Image.open(image_path) as img:
        normalized = ImageOps.exif_transpose(img).convert("RGB")
        width, height = normalized.size
        longest = max(width, height)
        if longest > max_side:
            scale = max_side / longest
            new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
            normalized = normalized.resize(new_size, Image.Resampling.LANCZOS)
            width, height = normalized.size
        buffer = BytesIO()
        normalized.save(buffer, format="JPEG", quality=85, optimize=True)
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
            raise RuntimeError(f"Vision API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Vision API network error: {exc.reason}") from exc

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
            raise RuntimeError(f"Gemini response returned no candidates: {raw!r}")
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
            raise RuntimeError(f"OpenAI response returned no choices: {raw!r}")
        message = choices[0].get("message", {})
        text = str(message.get("content", "")).strip()
        usage = raw.get("usage", {})
        return ModelResponse(
            text=text,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
            model=str(raw.get("model", config.model)),
        )
