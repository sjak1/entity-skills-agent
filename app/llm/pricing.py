"""Lightweight model token pricing estimator for observability and eval cost tracking."""

from __future__ import annotations

# (input_usd_per_1m_tokens, output_usd_per_1m_tokens)
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "openai.gpt-oss-120b": (0.15, 0.60),
    "openai.gpt-oss-120b-1:0": (0.15, 0.60),
    "openai.gpt-oss-20b": (0.07, 0.30),
    "openai.gpt-oss-20b-1:0": (0.07, 0.30),
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
}


def estimate_cost_usd(
    model_id: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float:
    """Return estimated USD cost for a call, or 0.0 for mock/unknown token counts."""
    if not input_tokens and not output_tokens:
        return 0.0
    if model_id.startswith("mock"):
        return 0.0

    # Match exact model_id or strip provider prefix (e.g. bedrock_mantle/openai.gpt-oss-120b)
    normalized = model_id.split("/")[-1]
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(normalized, (0.15, 0.60))
    cost = ((input_tokens or 0) * in_rate + (output_tokens or 0) * out_rate) / 1_000_000.0
    return round(cost, 6)
