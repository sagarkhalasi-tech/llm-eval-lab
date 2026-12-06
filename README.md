# llm-eval-lab

[![CI](https://github.com/sagarkhalasi-tech/llm-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/sagarkhalasi-tech/llm-eval-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Coverage](https://img.shields.io/badge/coverage-80%25%2B-brightgreen.svg)](pyproject.toml)

Offline-first **LLM evaluation engineering** lab by **Sagar Khalasi** (QE Consultant / Sr. Staff SDET, 13+ yrs).

Golden datasets, deterministic mock models, metrics, LLM-as-judge calibration, safety suites, and CI regression gates — all runnable without an API key.

## Why this repo

Portfolio-ready, production-shaped harness for teams that need:

- reproducible offline CI evaluation
- classical + lightweight semantic metrics
- judge calibration (kappa, position bias)
- safety / robustness probes
- bootstrap regression gates with HTML/Markdown reports

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

llm-eval run \
  --dataset data/golden/customer_support_qa.jsonl \
  --provider mock \
  --samples 1 \
  --output artifacts/eval_results.json

pytest
ruff check src tests && mypy src
```

Optional live provider (never required for CI):

```bash
export OPENAI_API_KEY=sk-...
pip install -e ".[openai]"
llm-eval run --dataset data/golden/summarization.jsonl --provider openai
```

## Architecture

```mermaid
flowchart LR
  DS[Golden datasets<br/>JSONL / YAML] --> Runner
  Model[Model adapter<br/>Mock / OpenAI] --> Runner
  Runner --> Results[EvalRunResult JSON]
  Results --> Metrics
  Results --> Judge[LLM-as-judge]
  Results --> Safety
  Results --> Gate[Regression gate]
  Metrics --> Report[HTML / Markdown report]
  Judge --> Report
  Safety --> Report
  Gate --> Report
  Report --> CI[GitHub Actions summary + artifact]
```

## Eval pipeline flow

```mermaid
sequenceDiagram
  participant CLI as llm-eval CLI
  participant DS as Dataset loader
  participant M as Model adapter
  participant S as Scorer / suites
  participant G as Regression gate
  participant R as Reporter

  CLI->>DS: load JSONL/YAML
  loop each item x N samples
    CLI->>M: generate(prompt)
    M-->>CLI: text + latency + tokens
  end
  CLI->>S: score / judge / safety
  CLI->>G: compare vs baseline (bootstrap CI)
  G-->>CLI: pass/fail
  CLI->>R: write report + history
```

## Metrics taxonomy

```mermaid
mindmap
  root((Metrics))
    Quality
      Exact match
      Token F1
      ROUGE-L
      TF-IDF cosine
    Structure
      JSON validity
      JSON Schema
    Efficiency
      Latency stats
      Token cost
    Judge
      Rubric 1-5
      Pairwise winner
      Cohen kappa
    Safety
      Groundedness
      Injection pass rate
      PII leak score
      Self-consistency
      Paraphrase robustness
```

## CI regression-gate flow

```mermaid
flowchart TD
  A[Offline mock eval run] --> B[Candidate results JSON]
  C[Checked-in baseline] --> D[llm-eval compare]
  B --> D
  D --> E{Bootstrap CI for delta<br/>entirely below 0?}
  E -->|yes| F[Fail CI gate]
  E -->|no| G[Pass gate]
  B --> H[llm-eval report]
  D --> H
  H --> I[Job summary + artifacts]
```

## Sample report output

```markdown
# Eval report: customer_support_qa

- Model: `mock-v1`
- Items: **20**
- Samples: **20**

## Aggregate metrics
| Metric | Score |
|---|---:|
| exact_match | 1.0000 |
| token_f1 | 1.0000 |
| rouge_l | 1.0000 |
| semantic_similarity | 1.0000 |

## Regression gate
- Gate failed: **False**
- Regressed metrics: none
```

## Folder structure

```text
src/llm_eval_lab/
  models/        # mock + optional OpenAI adapters
  datasets/      # YAML/JSONL loaders
  metrics/       # EM, F1, ROUGE-L, TF-IDF, schema, latency, cost
  judge/         # rubric, pairwise, kappa, position bias
  safety/        # groundedness, injection, PII, consistency, paraphrase
  regression/    # bootstrap CI compare + history
  reporting/     # Markdown/HTML reports
  cli.py         # llm-eval entrypoint
data/
  golden/        # customer-support QA + summarization goldens
  judge/         # human-labelled calibration set
  safety/        # injection + groundedness cases
  baselines/     # frozen baseline for CI gate
tests/           # unit + Hypothesis property tests
.github/         # CI, issue/PR templates
```

## How to add a dataset

1. Create `data/golden/my_task.jsonl` with `id`, `prompt`, `expected`.
2. Run: `llm-eval run --dataset data/golden/my_task.jsonl --provider mock`.
3. Add a loader assertion in `tests/test_datasets.py`.

## How to add a metric

1. Add a pure function under `src/llm_eval_lab/metrics/`.
2. Export it and wire into `score_run` if it should appear in aggregates.
3. Cover with unit + Hypothesis tests (bounded range / identity).

See [CONTRIBUTING.md](CONTRIBUTING.md).

## CLI surface

| Command | Purpose |
|---------|---------|
| `llm-eval run` | Execute N samples per golden item |
| `llm-eval calibrate-judge` | Kappa + position-bias calibration |
| `llm-eval safety` | Groundedness / injection / PII / consistency / paraphrase |
| `llm-eval compare` | Baseline vs candidate bootstrap regression gate |
| `llm-eval report` | Markdown/HTML report + history + Actions summary |

## License

[MIT](LICENSE) © Sagar Khalasi
