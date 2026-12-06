"""CLI entrypoint: ``llm-eval run``."""

from __future__ import annotations

from pathlib import Path

import click

from llm_eval_lab import __version__
from llm_eval_lab.metrics.scoring import score_run
from llm_eval_lab.runner import run_eval_from_path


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


if __name__ == "__main__":  # pragma: no cover
    main()
