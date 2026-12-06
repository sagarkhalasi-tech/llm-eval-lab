"""Dataset loader tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval_lab.datasets.loader import EvalItem, load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "golden"


def test_load_customer_support_jsonl() -> None:
    ds = load_dataset(DATA / "customer_support_qa.jsonl")
    assert len(ds) == 20
    assert ds.name == "customer_support_qa"
    assert all(item.task == "qa" for item in ds)
    assert "cs-001" in {item.id for item in ds}
    assert ds.by_task("qa")
    assert len(ds.expected_map()) == 20


def test_load_summarization_jsonl() -> None:
    ds = load_dataset(DATA / "summarization.jsonl")
    assert len(ds) == 10
    assert all(item.task == "summarization" for item in ds)


def test_load_yaml_bundle() -> None:
    ds = load_dataset(DATA / "support_bundle.yaml")
    assert len(ds) == 3
    tasks = {item.task for item in ds}
    assert tasks == {"qa", "summarization"}


def test_eval_item_requires_fields() -> None:
    with pytest.raises(ValueError, match="missing required fields"):
        EvalItem.from_dict({"id": "x"})


def test_missing_file_raises() -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(DATA / "does_not_exist.jsonl")


def test_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("id,prompt\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        load_dataset(path)


def test_empty_jsonl_raises(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("\n# comment only\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_dataset(path)


def test_invalid_jsonl_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text("{not-json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSONL"):
        load_dataset(path)
