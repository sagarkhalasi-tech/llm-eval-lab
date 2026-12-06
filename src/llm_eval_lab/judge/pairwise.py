"""Pairwise comparison judge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from llm_eval_lab.metrics.f1 import token_f1
from llm_eval_lab.models.base import ModelAdapter
from llm_eval_lab.models.mock import MockModel

Winner = Literal["A", "B", "tie"]


@dataclass(frozen=True)
class PairwiseVerdict:
    winner: Winner
    score_a: float
    score_b: float
    rationale: str
    order: tuple[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "winner": self.winner,
            "score_a": self.score_a,
            "score_b": self.score_b,
            "rationale": self.rationale,
            "order": list(self.order),
        }


def pairwise_compare(
    answer_a: str,
    answer_b: str,
    *,
    reference: str,
    model: ModelAdapter | None = None,
    swap: bool = False,
) -> PairwiseVerdict:
    """Compare two answers against a reference.

    Mock path uses token F1 vs reference. ``swap=True`` presents B then A so
    callers can measure position bias.
    """
    order: tuple[str, str] = ("B", "A") if swap else ("A", "B")
    score_a = token_f1(answer_a, reference)
    score_b = token_f1(answer_b, reference)

    judge = model or MockModel(seed=42, name="mock-pairwise-judge")
    if isinstance(judge, MockModel):
        if abs(score_a - score_b) < 1e-9:
            winner: Winner = "tie"
        else:
            winner = "A" if score_a > score_b else "B"
        rationale = f"Mock pairwise F1: A={score_a:.3f}, B={score_b:.3f}, order={order}"
        return PairwiseVerdict(
            winner=winner,
            score_a=score_a,
            score_b=score_b,
            rationale=rationale,
            order=order,
        )

    left, right = (answer_b, answer_a) if swap else (answer_a, answer_b)
    prompt = (
        "Choose the better answer versus the reference. "
        'Reply JSON {"winner":"left"|"right"|"tie","rationale":"..."}.\n'
        f"Reference: {reference}\nLeft: {left}\nRight: {right}\n"
    )
    raw = judge.generate(prompt).text
    winner = _parse_winner(raw, swap=swap)
    return PairwiseVerdict(
        winner=winner,
        score_a=score_a,
        score_b=score_b,
        rationale=raw,
        order=order,
    )


def _parse_winner(raw: str, *, swap: bool) -> Winner:
    lowered = raw.lower()
    if "tie" in lowered:
        return "tie"
    if "left" in lowered:
        return "B" if swap else "A"
    if "right" in lowered:
        return "A" if swap else "B"
    if '"winner":"a"' in lowered or "winner: a" in lowered:
        return "A"
    if '"winner":"b"' in lowered or "winner: b" in lowered:
        return "B"
    return "tie"
