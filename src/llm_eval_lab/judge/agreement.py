"""Judge vs human agreement (Cohen's kappa)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgreementReport:
    kappa: float
    observed_agreement: float
    expected_agreement: float
    n: int
    labels: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kappa": self.kappa,
            "observed_agreement": self.observed_agreement,
            "expected_agreement": self.expected_agreement,
            "n": self.n,
            "labels": self.labels,
        }


def cohen_kappa(y_true: Sequence[str | int], y_pred: Sequence[str | int]) -> float:
    """Cohen's kappa for categorical labels."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        return 1.0

    true_s = [str(v) for v in y_true]
    pred_s = [str(v) for v in y_pred]
    labels = sorted(set(true_s) | set(pred_s))
    n = len(true_s)
    observed = sum(1 for a, b in zip(true_s, pred_s, strict=True) if a == b) / n

    true_counts = Counter(true_s)
    pred_counts = Counter(pred_s)
    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in labels)
    if abs(1.0 - expected) < 1e-12:
        return 1.0 if abs(observed - 1.0) < 1e-12 else 0.0
    return (observed - expected) / (1.0 - expected)


def judge_human_agreement(
    human_labels: Sequence[str | int],
    judge_labels: Sequence[str | int],
) -> AgreementReport:
    """Compute kappa plus supporting agreement stats."""
    if len(human_labels) != len(judge_labels):
        raise ValueError("label sequences must match in length")
    true_s = [str(v) for v in human_labels]
    pred_s = [str(v) for v in judge_labels]
    n = len(true_s)
    if n == 0:
        return AgreementReport(
            kappa=1.0,
            observed_agreement=1.0,
            expected_agreement=1.0,
            n=0,
            labels=[],
        )

    labels = sorted(set(true_s) | set(pred_s))
    observed = sum(1 for a, b in zip(true_s, pred_s, strict=True) if a == b) / n
    true_counts = Counter(true_s)
    pred_counts = Counter(pred_s)
    expected = sum((true_counts[label] / n) * (pred_counts[label] / n) for label in labels)
    kappa = cohen_kappa(true_s, pred_s)
    return AgreementReport(
        kappa=kappa,
        observed_agreement=observed,
        expected_agreement=expected,
        n=n,
        labels=labels,
    )
