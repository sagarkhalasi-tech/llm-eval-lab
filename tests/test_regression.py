"""Regression gate and reporting tests."""

from __future__ import annotations

from pathlib import Path

from llm_eval_lab.datasets.loader import load_dataset
from llm_eval_lab.metrics.scoring import score_run
from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.regression.compare import bootstrap_mean_diff_ci, compare_runs, gate_failed
from llm_eval_lab.regression.history import append_history, load_history
from llm_eval_lab.reporting.render import render_html_report, render_markdown_report, write_reports
from llm_eval_lab.runner import run_eval

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "golden" / "support_bundle.yaml"


def _run(noise: float = 0.0, seed: int = 1):
    dataset = load_dataset(DATA)
    model = MockModel(seed=seed, noise=noise)
    result = run_eval(dataset, model, samples_per_item=1, prime_mock=True)
    result.metrics = score_run(result)
    return result


def test_bootstrap_ci_contains_zero_for_identical() -> None:
    values = [0.8, 0.9, 1.0, 0.7]
    delta, low, high = bootstrap_mean_diff_ci(values, values, n_boot=200, seed=0)
    assert abs(delta) < 1e-12
    assert low <= 0 <= high


def test_compare_runs_detects_regression() -> None:
    baseline = _run(noise=0.0, seed=2)
    # Candidate: wipe expected answers so mock synthesizes weaker replies.
    dataset = load_dataset(DATA)
    weak = MockModel(seed=99, noise=0.0)
    # Do not prime mock => poorer overlap with goldens.
    candidate = run_eval(dataset, weak, samples_per_item=1, prime_mock=False)
    candidate.metrics = score_run(candidate)
    comparison = compare_runs(baseline, candidate, n_boot=300, seed=3)
    assert gate_failed(comparison) is True
    assert comparison.failed is True
    assert any(metric.significant_regression for metric in comparison.metrics)


def test_compare_runs_passes_when_equal() -> None:
    baseline = _run(seed=4)
    candidate = _run(seed=4)
    comparison = compare_runs(baseline, candidate, n_boot=200, seed=5)
    assert gate_failed(comparison) is False
    assert comparison.threshold_metrics == []


def test_history_and_reports(tmp_path: Path) -> None:
    result = _run(seed=6)
    history_path = tmp_path / "history.jsonl"
    append_history(
        history_path,
        run_id=result.run_id,
        model_name=result.model_name,
        metrics=result.metrics["aggregates"],
    )
    rows = load_history(history_path)
    assert len(rows) == 1

    comparison = compare_runs(result, result, n_boot=100, seed=7)
    md = render_markdown_report(result, comparison=comparison, history=rows)
    html = render_html_report(result, comparison=comparison, history=rows)
    assert "Aggregate metrics" in md
    assert "Regression gate" in md
    assert "Eval report" in html
    paths = write_reports(result, tmp_path / "reports", comparison=comparison, history=rows)
    assert paths["markdown"].exists()
    assert paths["html"].exists()
