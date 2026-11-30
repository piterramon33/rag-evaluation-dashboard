"""Turn recorded token usage into dollars.

Cost is always computed from the ``usage`` block the API returned and the model that
actually served the request, never from a length estimate. A model missing from the
table costs ``None`` (unknown), not zero, so an unpriced run cannot look free.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

# First-party Claude API list prices in USD per million tokens, as of 2026-11-03:
# (input, output, cache read). Cache writes bill at 1.25x input (5-minute TTL).
# Override or extend with a JSON file named by RAGEVAL_PRICES:
#   {"my-model": {"input": 1.0, "output": 2.0, "cache_read": 0.1}}
PRICES_AS_OF = "2026-11-03"
_LIST_PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.00, 40.00, 0.20),
    "claude-mythos-5-2": (8.00, 40.00, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-opus-5": (5.00, 25.00, 0.50),
    "claude-opus-4-8": (5.00, 25.00, 0.50),
    "claude-opus-4-7": (5.00, 25.00, 0.50),
    "claude-opus-4-6": (5.00, 25.00, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 0.20),
    "claude-sonnet-4-6": (3.00, 15.00, 0.30),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-haiku-4-5": (1.00, 5.00, 0.10),
}
CACHE_WRITE_MULTIPLIER = 1.25


def _prices() -> dict[str, tuple[float, float, float]]:
    prices = dict(_LIST_PRICES)
    override = os.environ.get("RAGEVAL_PRICES")
    if override:
        for model, entry in json.loads(Path(override).read_text(encoding="utf-8")).items():
            prices[model] = (
                float(entry["input"]),
                float(entry["output"]),
                float(entry.get("cache_read", entry["input"] * 0.1)),
            )
    return prices


def cost_usd(model: str | None, usage: dict[str, int] | None) -> float | None:
    """Dollar cost of one request. 0.0 when no model ran; None when the model is unpriced."""
    if not usage:
        return 0.0 if model is None else None
    if model is None:
        return None
    price = _prices().get(model)
    if price is None:
        return None
    per_input, per_output, per_cache_read = price
    return (
        usage.get("input_tokens", 0) * per_input
        + usage.get("output_tokens", 0) * per_output
        + usage.get("cache_read_input_tokens", 0) * per_cache_read
        + usage.get("cache_creation_input_tokens", 0) * per_input * CACHE_WRITE_MULTIPLIER
    ) / 1_000_000
