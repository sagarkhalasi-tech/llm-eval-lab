"""Self-consistency / variance across N samples."""

from __future__ import annotations

from statistics import mean

from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.metrics.tokenize import normalize_text


def self_consistency_score(samples: list[str]) -> float:
    """Average pairwise token-F1 across samples (1.0 = identical).

    Also treats normalized exact duplicates as fully consistent.
    """
    if len(samples) <= 1:
        return 1.0

    normalized = [normalize_text(sample) for sample in samples]
    if len(set(normalized)) == 1:
        return 1.0

    scores: list[float] = []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            scores.append(token_f1(samples[i], samples[j]))
    return float(mean(scores)) if scores else 1.0
