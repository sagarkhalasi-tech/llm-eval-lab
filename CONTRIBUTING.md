# Contributing to llm-eval-lab

Thanks for helping improve this offline-first LLM evaluation harness.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Checks before opening a PR

```bash
ruff check src tests
ruff format --check src tests
mypy src
pytest --cov=llm_eval_lab
llm-eval run --dataset data/golden/customer_support_qa.jsonl --provider mock --output artifacts/eval_results.json
```

## Adding a dataset

1. Add a JSONL or YAML file under `data/golden/` (or `data/safety/`, `data/judge/`).
2. Required item fields: `id`, `prompt`, `expected` (optional: `task`, `context`, `metadata`).
3. Load it with `load_dataset(path)` or pass it to `llm-eval run --dataset ...`.
4. Add a focused unit test that asserts item count / task tags.

## Adding a metric

1. Implement a pure function under `src/llm_eval_lab/metrics/`.
2. Export it from `metrics/__init__.py`.
3. Wire it into `score_item` / `score_run` if it belongs in the default aggregate report.
4. Add unit tests and, when feasible, a Hypothesis property (bounded range, identity, monotonicity).

## CI expectations

- All unit tests, ruff, and mypy must pass.
- Offline eval / safety / judge calibration must run without `OPENAI_API_KEY`.
- The regression gate compares the candidate mock run to `data/baselines/customer_support_baseline.json` and fails only on statistically significant regressions.

## Commit style

Use conventional commits (`feat`, `fix`, `docs`, `test`, `chore`, `refactor`).
