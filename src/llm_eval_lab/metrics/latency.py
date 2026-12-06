"""Latency aggregation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean, median


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    max_ms: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "max_ms": self.max_ms,
        }


def summarize_latency(latencies_ms: list[float]) -> LatencyStats:
    """Compute basic latency stats; empty input yields zeros."""
    if not latencies_ms:
        return LatencyStats(count=0, mean_ms=0.0, median_ms=0.0, p95_ms=0.0, max_ms=0.0)

    ordered = sorted(latencies_ms)
    idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return LatencyStats(
        count=len(ordered),
        mean_ms=float(mean(ordered)),
        median_ms=float(median(ordered)),
        p95_ms=float(ordered[idx]),
        max_ms=float(ordered[-1]),
    )
