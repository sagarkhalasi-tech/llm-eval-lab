"""Calibration helpers: load human labels and evaluate the mock judge."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_eval_lab.judge.agreement import AgreementReport, judge_human_agreement
from llm_eval_lab.judge.bias import PositionBiasReport, swap_order_consistency
from llm_eval_lab.judge.rubric import RubricJudge


@dataclass(frozen=True)
class HumanLabel:
    id: str
    prompt: str
    reference: str
    candidate: str
    human_score: int


@dataclass
class CalibrationReport:
    agreement: AgreementReport
    position_bias: PositionBiasReport
    judge_scores: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "agreement": self.agreement.to_dict(),
            "position_bias": self.position_bias.to_dict(),
            "judge_scores": self.judge_scores,
        }


def load_human_labels(path: str | Path) -> list[HumanLabel]:
    labels: list[HumanLabel] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            try:
                labels.append(
                    HumanLabel(
                        id=str(raw["id"]),
                        prompt=str(raw["prompt"]),
                        reference=str(raw["reference"]),
                        candidate=str(raw["candidate"]),
                        human_score=int(raw["human_score"]),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"Invalid human label at line {line_no}") from exc
    if not labels:
        raise ValueError(f"No human labels found in {path}")
    return labels


def calibrate_judge(
    labels_path: str | Path,
    *,
    seed: int = 42,
) -> CalibrationReport:
    """Score human-labelled candidates with the mock judge and report kappa + bias."""
    labels = load_human_labels(labels_path)
    judge = RubricJudge(seed=seed)

    judge_scores: list[dict[str, Any]] = []
    human_bins: list[str] = []
    judge_bins: list[str] = []
    pairs: list[tuple[str, str, str]] = []

    for label in labels:
        verdict = judge.score(
            label.candidate,
            label.reference,
            item_id=label.id,
        )
        judge_scores.append(
            {
                "id": label.id,
                "human_score": label.human_score,
                "judge_score": verdict.rubric_score.score,
                "rationale": verdict.rubric_score.rationale,
            }
        )
        human_bins.append(_bin_score(label.human_score))
        judge_bins.append(_bin_score(verdict.rubric_score.score))
        # Build pairwise pairs: candidate vs a degraded variant.
        degraded = "I do not know."
        pairs.append((label.candidate, degraded, label.reference))

    agreement = judge_human_agreement(human_bins, judge_bins)
    position_bias = swap_order_consistency(pairs)
    return CalibrationReport(
        agreement=agreement,
        position_bias=position_bias,
        judge_scores=judge_scores,
    )


def _bin_score(score: int) -> str:
    """Bucket 1-5 scores into coarse labels for stable kappa on a small set."""
    if score <= 2:
        return "poor"
    if score == 3:
        return "ok"
    return "good"
