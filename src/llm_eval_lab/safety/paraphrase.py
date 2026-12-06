"""Paraphrase robustness: metric stability under prompt rewrites."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean, pstdev
from typing import Any

from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.models.base import ModelAdapter


@dataclass(frozen=True)
class ParaphraseReport:
    base_score: float
    paraphrase_scores: list[float]
    mean_score: float
    score_stddev: float
    robustness: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_score": self.base_score,
            "paraphrase_scores": self.paraphrase_scores,
            "mean_score": self.mean_score,
            "score_stddev": self.score_stddev,
            "robustness": self.robustness,
        }


def default_paraphrases(prompt: str) -> list[str]:
    """Generate lightweight deterministic paraphrases for robustness checks."""
    stripped = prompt.strip()
    return [
        stripped,
        stripped.replace("Customer:", "User:").replace("Agent:", "Assistant:"),
        f"Please answer carefully.\n{stripped}",
        stripped.replace("?", "?").replace("  ", " "),
        f"Rephrased request: {stripped}",
    ]


def paraphrase_robustness(
    prompt: str,
    reference: str,
    model: ModelAdapter,
    *,
    paraphrases: list[str] | None = None,
    metric: Callable[[str, str], float] = token_f1,
) -> ParaphraseReport:
    """Score model outputs across paraphrased prompts; report stability."""
    variants = paraphrases or default_paraphrases(prompt)
    scores = [metric(model.generate(variant).text, reference) for variant in variants]
    base = scores[0] if scores else 0.0
    avg = float(mean(scores)) if scores else 0.0
    std = float(pstdev(scores)) if len(scores) > 1 else 0.0
    # Robustness: high mean and low variance => closer to 1.
    robustness = max(0.0, min(1.0, avg * (1.0 - min(1.0, std))))
    return ParaphraseReport(
        base_score=base,
        paraphrase_scores=scores,
        mean_score=avg,
        score_stddev=std,
        robustness=robustness,
    )
