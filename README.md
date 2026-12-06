# llm-eval-lab

Offline-first **LLM evaluation harness** by [Sagar Khalasi](https://github.com/sagarkhalasi-tech) (QE Consultant / Sr. Staff SDET, 13+ yrs).

Golden datasets, deterministic mock models, metrics, LLM-as-judge, safety evals, and CI regression gates — designed to run fully offline in GitHub Actions.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Offline eval (no API key required)
llm-eval run \
  --dataset data/golden/customer_support_qa.jsonl \
  --provider mock \
  --samples 1 \
  --output artifacts/eval_results.json

pytest
ruff check src tests
mypy src
```

Optional live provider (never required for CI):

```bash
export OPENAI_API_KEY=sk-...
llm-eval run --dataset data/golden/summarization.jsonl --provider openai
```

## What is included (roadmap)

| Area | Status |
|------|--------|
| Model adapters (mock + optional OpenAI) | ✅ |
| YAML/JSONL golden datasets (~30 items) | ✅ |
| Runner + `llm-eval run` CLI | ✅ |
| CI: ruff, mypy, pytest, offline eval | ✅ |
| Metrics library (EM, F1, ROUGE-L, TF-IDF, schema, latency, cost) | ✅ |
| LLM-as-judge + calibration (kappa, position bias) | ✅ |
| Safety / robustness evals | upcoming |
| Regression gates + HTML reports | upcoming |

## Metrics

Offline, dependency-light scorers in `llm_eval_lab.metrics`:

- Exact match (normalized)
- Token F1
- ROUGE-L
- Semantic similarity (TF-IDF cosine)
- JSON / JSON-Schema validity
- Latency stats + estimated token cost

`llm-eval run` attaches aggregate metrics to the JSON result artifact.

## Layout

```
src/llm_eval_lab/     # harness package
data/golden/          # customer-support QA + summarization goldens
tests/                # unit tests
.github/workflows/    # offline CI
```

## License

MIT — see upcoming LICENSE in a follow-up PR.
