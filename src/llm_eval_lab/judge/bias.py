"""Position-bias checks for pairwise judges."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from llm_eval_lab.judge.pairwise import PairwiseVerdict, pairwise_compare
from llm_eval_lab.models.base import ModelAdapter


@dataclass(frozen=True)
class PositionBiasReport:
    pairs: int
    consistent: int
    flipped: int
    consistency_rate: float
    flip_rate: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": self.pairs,
            "consistent": self.consistent,
            "flipped": self.flipped,
            "consistency_rate": self.consistency_rate,
            "flip_rate": self.flip_rate,
        }


def swap_order_consistency(
    pairs: Sequence[tuple[str, str, str]],
    *,
    model: ModelAdapter | None = None,
) -> PositionBiasReport:
    """Run each pair in both orders; count preference flips.

    Each triple is ``(answer_a, answer_b, reference)``.
    """
    consistent = 0
    flipped = 0
    for answer_a, answer_b, reference in pairs:
        first = pairwise_compare(answer_a, answer_b, reference=reference, model=model, swap=False)
        second = pairwise_compare(answer_a, answer_b, reference=reference, model=model, swap=True)
        if _is_flip(first, second):
            flipped += 1
        else:
            consistent += 1

    total = len(pairs)
    consistency_rate = (consistent / total) if total else 1.0
    flip_rate = (flipped / total) if total else 0.0
    return PositionBiasReport(
        pairs=total,
        consistent=consistent,
        flipped=flipped,
        consistency_rate=consistency_rate,
        flip_rate=flip_rate,
    )


def position_bias_rate(report: PositionBiasReport) -> float:
    """Alias for flip rate under order swap."""
    return report.flip_rate


def _is_flip(first: PairwiseVerdict, second: PairwiseVerdict) -> bool:
    if first.winner == "tie" or second.winner == "tie":
        return first.winner != second.winner
    return first.winner != second.winner
