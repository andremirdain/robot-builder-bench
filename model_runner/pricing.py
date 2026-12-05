"""List prices used to turn token counts into dollars. USD per million tokens.

Read on 2026-12-05 from the AI Gateway's public model list (which states it adds no markup) and
checked against each lab's own pricing page; ``gemini-4-neon`` was read the same day from OpenRouter's
public model list (https://openrouter.ai/api/v1/models), which also adds no markup. The dollars in
the results are these prices times the token counts the provider reported, not an invoice, except
where a gateway returns the charge with the response (OpenRouter does): then that figure is used.
A model that is not listed gets no dollar figure rather than a guess.
"""

from __future__ import annotations

from model_runner.backends.base import Usage

PRICES_READ_ON = "2026-12-05"

# input, cached input (cache read), cache write, output
PRICES = {
    "claude-fable-5-2": {"input": 8.00, "cached_input": 0.20, "cache_write": 10.00, "output": 40.00},
    "gpt-6.2-astra": {"input": 8.00, "cached_input": 0.40, "cache_write": 10.00, "output": 40.00},  # doubles above 272K input tokens; not modelled
    "gemini-4-carbon": {"input": 4.00, "cached_input": 0.20, "cache_write": 0.0, "output": 20.00},
    "gemini-4-neon": {"input": 3.00, "cached_input": 0.15, "cache_write": 0.0, "output": 15.00},  # implicit caching only: no cache write is billed
}
ALIASES = {"anthropic/claude-fable-5.2": "claude-fable-5-2", "openai/gpt-6.2-astra": "gpt-6.2-astra", "google/gemini-4-carbon": "gemini-4-carbon", "google/gemini-4-neon": "gemini-4-neon"}


def canonical(model: str) -> str:
    return ALIASES.get(model, model)


def cost_usd(provider: str, model: str, usage: Usage) -> float | None:
    """Dollars for one response, or None when the price is not known. Free for the scripted model."""
    if provider == "fake":
        return 0.0
    if usage.reported_cost_usd is not None:
        return usage.reported_cost_usd
    price = PRICES.get(canonical(model))
    if price is None:
        return None
    return (usage.input * price["input"] + usage.cached_input * price["cached_input"] + usage.cache_write * price["cache_write"] + usage.output * price["output"]) / 1_000_000
