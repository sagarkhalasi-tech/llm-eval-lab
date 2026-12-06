"""Token cost estimation (provider-agnostic rates)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostEstimate:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float
    prompt_rate_per_1k: float
    completion_rate_per_1k: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "cost_usd": self.cost_usd,
            "prompt_rate_per_1k": self.prompt_rate_per_1k,
            "completion_rate_per_1k": self.completion_rate_per_1k,
        }


def estimate_cost(
    prompt_tokens: int,
    completion_tokens: int,
    *,
    prompt_rate_per_1k: float = 0.00015,
    completion_rate_per_1k: float = 0.0006,
) -> CostEstimate:
    """Estimate USD cost from token counts and per-1k rates.

    Default rates approximate a cheap chat model; override for real providers.
    """
    if prompt_tokens < 0 or completion_tokens < 0:
        raise ValueError("token counts must be >= 0")
    cost = (prompt_tokens / 1000.0) * prompt_rate_per_1k + (
        completion_tokens / 1000.0
    ) * completion_rate_per_1k
    return CostEstimate(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        cost_usd=cost,
        prompt_rate_per_1k=prompt_rate_per_1k,
        completion_rate_per_1k=completion_rate_per_1k,
    )
