## Summary

## Changes

-

## Verification

```bash
pip install -e ".[dev]"
ruff check src tests && mypy src && pytest --cov=llm_eval_lab
llm-eval run --dataset data/golden/customer_support_qa.jsonl --provider mock --output artifacts/eval_results.json
```

## Checklist

- [ ] Tests added/updated
- [ ] Docs updated if behavior changed
- [ ] Offline CI path still works without `OPENAI_API_KEY`
