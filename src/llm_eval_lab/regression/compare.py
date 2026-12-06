"""Statistical comparison of baseline vs candidate eval runs."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from llm_eval_lab.metrics.scoring import score_run
from llm_eval_lab.results import EvalRunResult


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    significant_regression: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "baseline_mean": self.baseline_mean,
            "candidate_mean": self.candidate_mean,
            "delta": self.delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "significant_regression": self.significant_regression,
        }


@dataclass
class ComparisonResult:
    metrics: list[MetricComparison]
    failed: bool
    threshold_metrics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "failed": self.failed,
            "threshold_metrics": self.threshold_metrics,
            "metrics": [metric.to_dict() for metric in self.metrics],
        }


def bootstrap_mean_diff_ci(
    baseline: list[float],
    candidate: list[float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Bootstrap CI for mean(candidate) - mean(baseline)."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have equal length")
    if not baseline:
        return 0.0, 0.0, 0.0

    rng = random.Random(seed)
    n = len(baseline)
    observed = (sum(candidate) / n) - (sum(baseline) / n)
    diffs: list[float] = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        base_mean = sum(baseline[i] for i in idx) / n
        cand_mean = sum(candidate[i] for i in idx) / n
        diffs.append(cand_mean - base_mean)
    diffs.sort()
    low_idx = int((alpha / 2) * n_boot)
    high_idx = int((1 - alpha / 2) * n_boot) - 1
    high_idx = min(max(high_idx, 0), n_boot - 1)
    return observed, diffs[low_idx], diffs[high_idx]


def _per_item_metric(result: EvalRunResult, metric: str) -> list[float]:
    scored = score_run(result)
    values: list[float] = []
    for item in scored["items"]:
        values.append(float(item[metric]))
    return values


def compare_runs(
    baseline: EvalRunResult,
    candidate: EvalRunResult,
    *,
    metrics: list[str] | None = None,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> ComparisonResult:
    """Compare candidate against baseline; flag significant regressions."""
    metric_names = metrics or ["exact_match", "token_f1", "rouge_l", "semantic_similarity"]
    comparisons: list[MetricComparison] = []
    failed_metrics: list[str] = []

    for metric in metric_names:
        base_vals = _per_item_metric(baseline, metric)
        cand_vals = _per_item_metric(candidate, metric)
        if len(base_vals) != len(cand_vals):
            # Align on shared item count by truncation for mismatched datasets.
            n = min(len(base_vals), len(cand_vals))
            base_vals = base_vals[:n]
            cand_vals = cand_vals[:n]
        delta, low, high = bootstrap_mean_diff_ci(
            base_vals,
            cand_vals,
            n_boot=n_boot,
            alpha=alpha,
            seed=seed,
        )
        # Significant regression: CI entirely below 0.
        is_regression = high < 0
        if is_regression:
            failed_metrics.append(metric)
        comparisons.append(
            MetricComparison(
                metric=metric,
                baseline_mean=(sum(base_vals) / len(base_vals)) if base_vals else 0.0,
                candidate_mean=(sum(cand_vals) / len(cand_vals)) if cand_vals else 0.0,
                delta=delta,
                ci_low=low,
                ci_high=high,
                significant_regression=is_regression,
            )
        )

    return ComparisonResult(
        metrics=comparisons,
        failed=bool(failed_metrics),
        threshold_metrics=failed_metrics,
    )


def gate_failed(comparison: ComparisonResult) -> bool:
    """CI gate helper: true when candidate has a significant regression."""
    return comparison.failed
