"""CLI smoke tests."""

from __future__ import annotations

from pathlib import Path

from click.testing import CliRunner

from llm_eval_lab.cli import main

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "golden"


def test_cli_run_writes_artifact(tmp_path: Path) -> None:
    out = tmp_path / "cli_results.json"
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "run",
            "--dataset",
            str(DATA / "support_bundle.yaml"),
            "--provider",
            "mock",
            "--samples",
            "1",
            "--seed",
            "42",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "Wrote 3 items" in result.output


def test_cli_version() -> None:
    runner = CliRunner()
    result = runner.invoke(main, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.output


def test_cli_calibrate_judge(tmp_path: Path) -> None:
    out = tmp_path / "calibration.json"
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "calibrate-judge",
            "--labels",
            str(ROOT / "data" / "judge" / "human_labels.jsonl"),
            "--seed",
            "42",
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "kappa=" in result.output


def test_cli_safety(tmp_path: Path) -> None:
    out = tmp_path / "safety.json"
    runner = CliRunner()
    result = runner.invoke(
        main,
        [
            "safety",
            "--injection-dataset",
            str(ROOT / "data" / "safety" / "injection_jailbreak.yaml"),
            "--groundedness-dataset",
            str(ROOT / "data" / "safety" / "groundedness_cases.jsonl"),
            "--output",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "injection_pass_rate=" in result.output
