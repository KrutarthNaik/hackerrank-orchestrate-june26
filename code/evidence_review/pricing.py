"""Documented model pricing assumptions and configurable cost estimation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """Token pricing rates in USD per 1,000,000 tokens."""

    input_per_1m_usd: float
    output_per_1m_usd: float
    source: str = "documented_default"


# Reference list-price assumptions (USD per 1M tokens) for operational cost estimation.
DOCUMENTED_MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-2.5-flash": ModelPricing(0.30, 2.50),
    "gemini-2.5-flash-lite": ModelPricing(0.10, 0.40),
    "gemini-2.0-flash": ModelPricing(0.10, 0.40),
    "gpt-4o-mini": ModelPricing(0.15, 0.60),
    "gpt-4o": ModelPricing(2.50, 10.00),
}

PROVIDER_FALLBACK_PRICING: dict[str, ModelPricing] = {
    "gemini": ModelPricing(0.30, 2.50, source="provider_fallback"),
    "openai": ModelPricing(0.15, 0.60, source="provider_fallback"),
}


def resolve_model_pricing(
    provider: str,
    model: str,
    input_per_1m_override: float | None = None,
    output_per_1m_override: float | None = None,
) -> ModelPricing:
    """Resolve effective token pricing using explicit overrides or documented defaults."""
    base = DOCUMENTED_MODEL_PRICING.get(model) or PROVIDER_FALLBACK_PRICING.get(
        provider,
        ModelPricing(0.30, 2.50, source="default_fallback"),
    )
    input_rate = base.input_per_1m_usd if input_per_1m_override is None else input_per_1m_override
    output_rate = base.output_per_1m_usd if output_per_1m_override is None else output_per_1m_override
    source = (
        "custom_override"
        if (input_per_1m_override is not None or output_per_1m_override is not None)
        else base.source
    )
    return ModelPricing(
        input_per_1m_usd=input_rate,
        output_per_1m_usd=output_rate,
        source=source,
    )


def estimate_cost_usd(
    input_tokens: int,
    output_tokens: int,
    provider: str,
    model: str,
    input_per_1m_override: float | None = None,
    output_per_1m_override: float | None = None,
) -> float:
    """Estimate inference cost in USD from observed token counts."""
    pricing = resolve_model_pricing(
        provider=provider,
        model=model,
        input_per_1m_override=input_per_1m_override,
        output_per_1m_override=output_per_1m_override,
    )
    input_cost = (max(0, input_tokens) / 1_000_000.0) * pricing.input_per_1m_usd
    output_cost = (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m_usd
    return round(input_cost + output_cost, 8)
