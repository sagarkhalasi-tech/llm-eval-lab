"""CLI entrypoint: ``llm-eval run`` / ``llm-eval calibrate-judge``."""

from __future__ import annotations

import json
from pathlib import Path

import click

from llm_eval_lab import __version__
from llm_eval_lab.judge.calibration import calibrate_judge
from llm_eval_lab.metrics.scoring import score_run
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


if __name__ == "__main__":  # pragma: no cover
    main()
