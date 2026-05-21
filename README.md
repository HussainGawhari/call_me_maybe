
# call-me-maybe

Simple Python project scaffold that links the provided local `llm_sdk` package and `data/input/` test files.

Default usage reads from `data/input/` and writes to `data/output/function_calls.json`.

Run with defaults:
```bash
uv run python -m src
```

Custom paths:
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json
```
