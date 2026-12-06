"""Exact match metrics."""

from __future__ import annotations

from llm_eval_lab.metrics.tokenize import normalize_text


def exact_match(prediction: str, reference: str, *, normalize: bool = True) -> float:
    """Return 1.0 if prediction equals reference, else 0.0."""
    if normalize:
        return 1.0 if normalize_text(prediction) == normalize_text(reference) else 0.0
    return 1.0 if prediction == reference else 0.0
