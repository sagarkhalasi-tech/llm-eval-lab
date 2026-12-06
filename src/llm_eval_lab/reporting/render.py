"""Render Markdown and HTML reports for eval / regression results."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from llm_eval_lab.regression.compare import ComparisonResult
from llm_eval_lab.results import EvalRunResult


def render_markdown_report(
    result: EvalRunResult,
    *,
    comparison: ComparisonResult | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    aggregates = (result.metrics or {}).get("aggregates", {})
    lines = [
        f"# Eval report: {result.dataset_name}",
        "",
        f"- Run ID: `{result.run_id}`",
        f"- Model: `{result.model_name}`",
        f"- Items: **{result.total_items}**",
        f"- Samples: **{result.total_samples}**",
        f"- Created: {result.created_at}",
        "",
        "## Aggregate metrics",
        "",
        "| Metric | Score |",
        "|---|---:|",
    ]
    for name, value in sorted(aggregates.items()):
        lines.append(f"| {name} | {float(value):.4f} |")

    if comparison is not None:
        lines.extend(
            [
                "",
                "## Regression gate",
                "",
                f"- Gate failed: **{comparison.failed}**",
                f"- Regressed metrics: {', '.join(comparison.threshold_metrics) or 'none'}",
                "",
                "| Metric | Baseline | Candidate | Delta | CI low | CI high | Regression |",
                "|---|---:|---:|---:|---:|---:|:---:|",
            ]
        )
        for metric in comparison.metrics:
            lines.append(
                "| {metric} | {baseline:.4f} | {candidate:.4f} | {delta:.4f} | "
                "{low:.4f} | {high:.4f} | {flag} |".format(
                    metric=metric.metric,
                    baseline=metric.baseline_mean,
                    candidate=metric.candidate_mean,
                    delta=metric.delta,
                    low=metric.ci_low,
                    high=metric.ci_high,
                    flag="YES" if metric.significant_regression else "no",
                )
            )

    if history:
        lines.extend(
            ["", "## Recent history", "", "| Timestamp | Model | token_f1 |", "|---|---|---:|"]
        )
        for row in history[-10:]:
            token_f1 = float((row.get("metrics") or {}).get("token_f1", 0.0))
            lines.append(
                f"| {row.get('timestamp', '')} | {row.get('model_name', '')} | {token_f1:.4f} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_html_report(
    result: EvalRunResult,
    *,
    comparison: ComparisonResult | None = None,
    history: list[dict[str, Any]] | None = None,
) -> str:
    md = render_markdown_report(result, comparison=comparison, history=history)
    # Minimal HTML wrapper (no external deps); keep content readable in Actions summary.
    escaped = md.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    body = "<br/>\n".join(escaped.splitlines())
    return (
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>Eval report {result.dataset_name}</title>"
        "<style>body{font-family:Georgia,serif;max-width:900px;margin:2rem auto;"
        "line-height:1.45;background:#f7f4ef;color:#1c1a16}"
        "code{background:#efe8dc;padding:0.1rem 0.3rem}</style>"
        f"</head><body><pre style='white-space:pre-wrap;font-family:inherit'>{body}</pre>"
        "</body></html>\n"
    )


def write_reports(
    result: EvalRunResult,
    output_dir: str | Path,
    *,
    comparison: ComparisonResult | None = None,
    history: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Write Markdown + HTML reports to ``output_dir``."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "report.md"
    html_path = out / "report.html"
    md_path.write_text(
        render_markdown_report(result, comparison=comparison, history=history),
        encoding="utf-8",
    )
    html_path.write_text(
        render_html_report(result, comparison=comparison, history=history),
        encoding="utf-8",
    )
    return {"markdown": md_path, "html": html_path}
