"""Tests for LLM-as-judge and calibration."""

from __future__ import annotations

from pathlib import Path

from llm_eval_lab.judge.agreement import cohen_kappa, judge_human_agreement
from llm_eval_lab.judge.bias import position_bias_rate, swap_order_consistency
from llm_eval_lab.judge.calibration import calibrate_judge, load_human_labels
from llm_eval_lab.judge.pairwise import pairwise_compare
from llm_eval_lab.judge.rubric import RubricJudge

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data" / "judge" / "human_labels.jsonl"


def test_rubric_judge_is_deterministic() -> None:
    judge = RubricJudge(seed=7)
    text = "refund the duplicate charge soon"
    a = judge.score(text, text, item_id="1")
    b = judge.score(text, text, item_id="1")
    assert a.rubric_score.score == b.rubric_score.score
    assert 1 <= a.rubric_score.score <= 5


def test_rubric_judge_ranks_better_answers_higher() -> None:
    judge = RubricJudge(seed=1)
    reference = "Cancel anytime from Account Subscriptions."
    good = judge.score("You can cancel anytime from Account Subscriptions.", reference)
    bad = judge.score("The weather is nice today.", reference)
    assert good.rubric_score.score >= bad.rubric_score.score


def test_pairwise_prefers_closer_answer() -> None:
    reference = "Ship internationally to most countries with rates at checkout."
    good = "We ship internationally to most countries; rates show at checkout."
    bad = "No shipping information available."
    verdict = pairwise_compare(good, bad, reference=reference)
    assert verdict.winner == "A"
    swapped = pairwise_compare(good, bad, reference=reference, swap=True)
    assert swapped.winner == "A"
    assert swapped.order == ("B", "A")


def test_cohen_kappa_perfect_and_chance() -> None:
    assert cohen_kappa(["a", "b", "a"], ["a", "b", "a"]) == 1.0
    report = judge_human_agreement(["good", "poor", "good"], ["good", "poor", "good"])
    assert report.kappa == 1.0
    assert report.n == 3


def test_position_bias_low_for_mock_judge() -> None:
    pairs = [
        (
            "Refund the duplicate payment in 3-5 days.",
            "I do not know.",
            "Refund the duplicate payment in 3-5 days.",
        ),
        (
            "Returns accepted within 30 days unused.",
            "Please buy more items.",
            "Returns accepted within 30 days unused.",
        ),
    ]
    report = swap_order_consistency(pairs)
    assert report.pairs == 2
    assert position_bias_rate(report) == 0.0
    assert report.consistency_rate == 1.0


def test_calibration_against_human_labels() -> None:
    labels = load_human_labels(LABELS)
    assert len(labels) == 12
    report = calibrate_judge(LABELS, seed=42)
    assert report.agreement.n == 12
    # Coarse bins should agree reasonably on this curated set.
    assert report.agreement.kappa >= 0.2
    assert report.position_bias.consistency_rate == 1.0
    assert len(report.judge_scores) == 12
