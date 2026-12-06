"""Baseline vs candidate regression gates with bootstrap CIs."""

from llm_eval_lab.regression.compare import (
    ComparisonResult,
    MetricComparison,
    bootstrap_mean_diff_ci,
    compare_runs,
    gate_failed,
)
from llm_eval_lab.regression.history import append_history, load_history

__all__ = [
    "ComparisonResult",
    "MetricComparison",
    "append_history",
    "bootstrap_mean_diff_ci",
    "compare_runs",
    "gate_failed",
    "load_history",
]
