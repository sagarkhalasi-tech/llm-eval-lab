"""ROUGE-L (Longest Common Subsequence based F-measure)."""

from __future__ import annotations

from llm_eval_lab.metrics.tokenize import tokenize


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    # DP with rolling rows for memory efficiency.
    prev = [0] * (len(b) + 1)
    for token_a in a:
        curr = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                curr.append(prev[j - 1] + 1)
            else:
                curr.append(max(prev[j], curr[-1]))
        prev = curr
    return prev[-1]


def rouge_l(prediction: str, reference: str, *, beta: float = 1.0) -> float:
    """Compute ROUGE-L F-measure (beta=1 => F1)."""
    pred = tokenize(prediction)
    ref = tokenize(reference)
    if not pred and not ref:
        return 1.0
    if not pred or not ref:
        return 0.0

    lcs = _lcs_length(pred, ref)
    if lcs == 0:
        return 0.0

    precision = lcs / len(pred)
    recall = lcs / len(ref)
    beta_sq = beta * beta
    return (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)
