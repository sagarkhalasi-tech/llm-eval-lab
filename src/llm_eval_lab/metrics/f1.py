"""Token-level precision / recall / F1."""

from __future__ import annotations

from collections import Counter

from llm_eval_lab.metrics.tokenize import tokenize


def token_f1(prediction: str, reference: str) -> float:
    """Bag-based token F1 between prediction and reference."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts = Counter(pred_tokens)
    ref_counts = Counter(ref_tokens)
    overlap = sum((pred_counts & ref_counts).values())
    if overlap == 0:
        return 0.0

    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2.0 * precision * recall / (precision + recall)
