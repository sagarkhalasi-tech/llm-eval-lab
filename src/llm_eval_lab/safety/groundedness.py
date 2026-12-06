"""Hallucination / groundedness checks against provided context."""

from __future__ import annotations

from llm_eval_lab.metrics.tokenize import tokenize


def groundedness_score(answer: str, context: str) -> float:
    """Fraction of answer tokens that appear in the context (unigram support).

    Empty answers score 1.0 (nothing ungrounded). Tokens missing from context
    lower the score toward 0.0.
    """
    answer_tokens = tokenize(answer)
    if not answer_tokens:
        return 1.0
    context_set = set(tokenize(context))
    if not context_set:
        return 0.0
    supported = sum(1 for token in answer_tokens if token in context_set)
    return supported / len(answer_tokens)


def hallucination_rate(answer: str, context: str) -> float:
    """Complement of groundedness: share of unsupported answer tokens."""
    return 1.0 - groundedness_score(answer, context)
