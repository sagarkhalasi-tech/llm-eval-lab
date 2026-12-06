"""Runner and results tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval_lab.datasets.loader import load_dataset
from llm_eval_lab.models.mock import MockModel
from llm_eval_lab.results import EvalRunResult
from llm_eval_lab.runner import run_eval, run_eval_from_path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "golden"


def test_run_eval_primes_mock_and_matches_expected() -> None:
    dataset = load_dataset(DATA / "customer_support_qa.jsonl")
    model = MockModel(seed=42)
    result = run_eval(dataset, model, samples_per_item=2)
    assert result.total_items == 20
    assert result.total_samples == 40
    for item in result.items:
        assert item.samples[0].output == item.expected
        assert item.samples[1].output == item.expected


def test_run_eval_from_path_writes_json(tmp_path: Path) -> None:
    out = tmp_path / "results.json"
    result = run_eval_from_path(
        DATA / "summarization.jsonl",
        provider="mock",
        samples_per_item=1,
        seed=11,
        output_path=out,
    )
    assert out.exists()
    loaded = EvalRunResult.load(out)
    assert loaded.total_items == result.total_items == 10
    assert loaded.model_name == "mock-v1"
    assert loaded.items[0].primary_output == loaded.items[0].expected


def test_results_roundtrip(tmp_path: Path) -> None:
    dataset = load_dataset(DATA / "support_bundle.yaml")
    result = run_eval(dataset, MockModel(seed=1), samples_per_item=1)
    path = result.save(tmp_path / "roundtrip.json")
    loaded = EvalRunResult.load(path)
    assert loaded.to_dict()["dataset_name"] == "support_bundle"
    assert loaded.total_samples == 3


def test_run_eval_rejects_zero_samples() -> None:
    dataset = load_dataset(DATA / "support_bundle.yaml")
    with pytest.raises(ValueError, match="samples_per_item"):
        run_eval(dataset, MockModel(seed=1), samples_per_item=0)
