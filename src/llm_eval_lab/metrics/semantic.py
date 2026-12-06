"""Lightweight offline semantic similarity via TF-IDF cosine."""

from __future__ import annotations

import math
from collections import Counter

from llm_eval_lab.metrics.tokenize import tokenize


def _tfidf_vectors(
    pred_tokens: list[str],
    ref_tokens: list[str],
) -> tuple[dict[str, float], dict[str, float]]:
    docs = [pred_tokens, ref_tokens]
    df: Counter[str] = Counter()
    for doc in docs:
        df.update(set(doc))

    def vectorize(tokens: list[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        n = len(tokens)
        vec: dict[str, float] = {}
        for term, count in tf.items():
            # Smoothed IDF over the two-document collection.
            idf = math.log((2 + 1) / (df[term] + 1)) + 1.0
            vec[term] = (count / n) * idf
        return vec

    return vectorize(pred_tokens), vectorize(ref_tokens)


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a) | set(b)
    dot = sum(a.get(k, 0.0) * b.get(k, 0.0) for k in keys)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def tfidf_cosine_similarity(prediction: str, reference: str) -> float:
    """TF-IDF cosine similarity in [0, 1] for a prediction/reference pair."""
    pred_tokens = tokenize(prediction)
    ref_tokens = tokenize(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if pred_tokens == ref_tokens:
        return 1.0
    pred_vec, ref_vec = _tfidf_vectors(pred_tokens, ref_tokens)
    score = _cosine(pred_vec, ref_vec)
    # Numerical noise can produce tiny negatives.
    return max(0.0, min(1.0, score))
