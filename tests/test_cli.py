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


def test_cli_compare_and_report(tmp_path: Path) -> None:
    runner = CliRunner()
    results = tmp_path / "results.json"
    run = runner.invoke(
        main,
        [
            "run",
            "--dataset",
            str(ROOT / "data" / "golden" / "support_bundle.yaml"),
            "--provider",
            "mock",
            "--output",
            str(results),
        ],
    )
    assert run.exit_code == 0, run.output

    regression = tmp_path / "regression.json"
    compare = runner.invoke(
        main,
        [
            "compare",
            "--baseline",
            str(results),
            "--candidate",
            str(results),
            "--n-boot",
            "100",
            "--output",
            str(regression),
            "--fail-on-regression",
        ],
    )
    assert compare.exit_code == 0, compare.output

    report_dir = tmp_path / "report"
    history = tmp_path / "history.jsonl"
    report = runner.invoke(
        main,
        [
            "report",
            "--results",
            str(results),
            "--comparison",
            str(regression),
            "--history",
            str(history),
            "--output-dir",
            str(report_dir),
            "--write-history",
        ],
    )
    assert report.exit_code == 0, report.output
    assert (report_dir / "report.md").exists()
    assert history.exists()
