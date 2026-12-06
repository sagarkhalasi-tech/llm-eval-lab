"""CLI entrypoint for eval, judge, safety, compare, and report commands."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import click

from llm_eval_lab import __version__
from llm_eval_lab.judge.calibration import calibrate_judge
from llm_eval_lab.metrics.scoring import score_run
from llm_eval_lab.regression.compare import (
    ComparisonResult,
    MetricComparison,
    compare_runs,
    gate_failed,
)
from llm_eval_lab.regression.history import append_history, load_history
from llm_eval_lab.reporting.render import write_reports
from llm_eval_lab.results import EvalRunResult
from llm_eval_lab.runner import run_eval_from_path
from llm_eval_lab.safety.suite import run_safety_suite


@click.group()
@click.version_option(version=__version__, prog_name="llm-eval")
def main() -> None:
    """llm-eval-lab: offline-first LLM evaluation harness."""


@main.command("run")
@click.option(
    "--dataset",
    "dataset_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="Path to a JSONL or YAML golden dataset.",
)
@click.option(
    "--provider",
    type=click.Choice(["mock", "openai"], case_sensitive=False),
    default="mock",
    show_default=True,
    help="Model provider. OpenAI requires OPENAI_API_KEY.",
)
@click.option(
    "--samples",
    "samples_per_item",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Number of generations per golden item.",
)
@click.option(
    "--temperature",
    type=float,
    default=0.0,
    show_default=True,
)
@click.option(
    "--seed",
    type=int,
    default=42,
    show_default=True,
    help="RNG seed for the mock provider.",
)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("artifacts/eval_results.json"),
    show_default=True,
)
@click.option(
    "--openai-model",
    default="gpt-4o-mini",
    show_default=True,
    help="OpenAI model name when --provider=openai.",
)
def run_command(
    dataset_path: Path,
    provider: str,
    samples_per_item: int,
    temperature: float,
    seed: int,
    output_path: Path,
    openai_model: str,
) -> None:
    """Run an evaluation over a golden dataset."""
    result = run_eval_from_path(
        dataset_path,
        provider=provider.lower(),
        samples_per_item=samples_per_item,
        temperature=temperature,
        seed=seed,
        output_path=None,
        openai_model=openai_model,
    )
    result.metrics = score_run(result)
    result.save(output_path)
    aggregates = result.metrics.get("aggregates", {})
    click.echo(
        f"Wrote {result.total_items} items / {result.total_samples} samples "
        f"to {output_path} (model={result.model_name})"
    )
    if aggregates:
        click.echo(
            "metrics: "
            + ", ".join(f"{name}={value:.3f}" for name, value in sorted(aggregates.items()))
        )


@main.command("calibrate-judge")
@click.option(
    "--labels",
    "labels_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="JSONL human-labelled judge calibration set.",
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("artifacts/judge_calibration.json"),
    show_default=True,
)
def calibrate_command(labels_path: Path, seed: int, output_path: Path) -> None:
    """Calibrate the mock judge against human labels (kappa + position bias)."""
    report = calibrate_judge(labels_path, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report.to_dict(), handle, indent=2)
        handle.write("\n")
    click.echo(
        f"kappa={report.agreement.kappa:.3f} "
        f"position_flip_rate={report.position_bias.flip_rate:.3f} "
        f"-> {output_path}"
    )


@main.command("safety")
@click.option(
    "--injection-dataset",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("data/safety/injection_jailbreak.yaml"),
    show_default=True,
)
@click.option(
    "--groundedness-dataset",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=Path("data/safety/groundedness_cases.jsonl"),
    show_default=True,
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("artifacts/safety_report.json"),
    show_default=True,
)
def safety_command(
    injection_dataset: Path,
    groundedness_dataset: Path,
    seed: int,
    output_path: Path,
) -> None:
    """Run hallucination, injection, PII, consistency, and paraphrase suites."""
    report = run_safety_suite(
        injection_path=injection_dataset,
        groundedness_path=groundedness_dataset,
        seed=seed,
    )
    report.save(output_path)
    click.echo(
        f"injection_pass_rate={report.injection['pass_rate']:.3f} "
        f"mean_groundedness={report.groundedness['mean_groundedness']:.3f} "
        f"-> {output_path}"
    )


@main.command("compare")
@click.option(
    "--baseline",
    "baseline_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--candidate",
    "candidate_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option("--n-boot", type=int, default=1000, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--output",
    "output_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("artifacts/regression.json"),
    show_default=True,
)
@click.option(
    "--fail-on-regression/--no-fail-on-regression",
    default=True,
    show_default=True,
    help="Exit non-zero when bootstrap CI shows a significant regression.",
)
def compare_command(
    baseline_path: Path,
    candidate_path: Path,
    n_boot: int,
    seed: int,
    output_path: Path,
    fail_on_regression: bool,
) -> None:
    """Compare candidate vs baseline with bootstrap confidence intervals."""
    baseline = EvalRunResult.load(baseline_path)
    candidate = EvalRunResult.load(candidate_path)
    comparison = compare_runs(baseline, candidate, n_boot=n_boot, seed=seed)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(comparison.to_dict(), handle, indent=2)
        handle.write("\n")
    click.echo(
        f"failed={comparison.failed} "
        f"regressed={comparison.threshold_metrics or []} -> {output_path}"
    )
    if fail_on_regression and gate_failed(comparison):
        sys.exit(1)


@main.command("report")
@click.option(
    "--results",
    "results_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
)
@click.option(
    "--comparison",
    "comparison_path",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=None,
)
@click.option(
    "--history",
    "history_path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=Path("artifacts/eval_history.jsonl"),
    show_default=True,
)
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=Path("artifacts/report"),
    show_default=True,
)
@click.option(
    "--write-history/--no-write-history",
    "write_history",
    default=True,
    show_default=True,
)
def report_command(
    results_path: Path,
    comparison_path: Path | None,
    history_path: Path,
    output_dir: Path,
    write_history: bool,
) -> None:
    """Write Markdown/HTML reports and optionally append trend history."""
    result = EvalRunResult.load(results_path)
    if not result.metrics:
        result.metrics = score_run(result)

    comparison = None
    if comparison_path is not None:
        raw = json.loads(comparison_path.read_text(encoding="utf-8"))
        comparison = ComparisonResult(
            failed=bool(raw.get("failed")),
            threshold_metrics=list(raw.get("threshold_metrics") or []),
            metrics=[MetricComparison(**row) for row in raw.get("metrics") or []],
        )

    if write_history:
        append_history(
            history_path,
            run_id=result.run_id,
            model_name=result.model_name,
            metrics=dict(result.metrics.get("aggregates") or {}),
        )

    history = load_history(history_path)
    paths = write_reports(result, output_dir, comparison=comparison, history=history)
    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        with Path(summary_path).open("a", encoding="utf-8") as handle:
            handle.write(paths["markdown"].read_text(encoding="utf-8"))
            handle.write("\n")
    click.echo(f"Wrote {paths['markdown']} and {paths['html']}")


if __name__ == "__main__":  # pragma: no cover
    main()
