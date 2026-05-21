<<<<<<< HEAD

# call-me-maybe

Simple Python project scaffold that links the provided local `llm_sdk` package and `data/input/` test files.

Default usage reads from `data/input/` and writes to `data/output/function_calls.json`.
=======
# Call Me Maybe - Local SDK Function Calling System

`call-me-maybe` is a local Python tool that uses a provided SDK-based language model to select a function and extract parameters from natural language prompts.

## Overview

The project is designed to run entirely locally using the provided `llm_sdk` package. It does not use external LLM APIs, high-level frameworks, or heuristic string matching to choose the function.

## Key Features

- Local SDK-based LLM inference only
- Token-level constrained decoding for function selection and argument extraction
- JSON-safe generation of parameter values
- Validation against function parameter schemas
- CLI-driven batch processing
- Graceful error handling for invalid prompts or schema mismatch

## Installation

### Prerequisites

- Python 3.11+
- Local workspace root containing `llm_sdk`

### Setup

1. Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

2. Install the project dependencies using Hatchling-compatible tooling:
>>>>>>> refs/remotes/origin/master

Run with defaults:
```bash
uv run python -m src
```

<<<<<<< HEAD
Custom paths:
=======
## Usage

Default execution uses input from `data/input/` and writes output to `data/output/`:

```bash
uv run python -m src
```

You can also specify custom file paths:

>>>>>>> refs/remotes/origin/master
```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
<<<<<<< HEAD
  --output data/output/function_calls.json
```
=======
  --output data/output/function_calls.json \
  --model-name Qwen/Qwen3-0.6B \
  --device cpu
```

### CLI Options

- `--functions-definition`: Path to JSON file with function metadata
- `--input`: Path to prompt input JSON
- `--output`: Path to save results
- `--model-name`: Local SDK model identifier
- `--device`: Execution device (`cpu`, `cuda`, `mps`)
- `--verbose`, `-v`: Enable debug logging

## Algorithm Explanation

1. Load function definitions and prompt requests.
2. For each prompt, use the local SDK to generate a function name from the available list.
3. The function name generation is token-level constrained so that only valid function name continuations are allowed.
4. For each required parameter, the decoder generates a JSON value one token at a time.
5. Every generated token is validated against a JSON prefix grammar before being accepted.
6. Once a complete JSON value is produced, it is parsed and validated against the parameter schema.
7. The final result is written as a JSON object containing the prompt, selected function name, and arguments.

## Design Decisions

- `LLMWrapper` interacts only with the public SDK methods: `encode()`, `decode()`, and `get_logits_from_input_ids()`.
- No OpenAI or external API packages are used in the user-facing code.
- Function selection is driven by the model, not by keyword heuristics or regex matching.
- The decoder enforces JSON validity on every generated token to prevent spontaneous or malformed output.
- Arguments are produced with a strong schema bias by using the known parameter types during generation.

## Performance Analysis

- Accuracy: The model is guided by constrained generation, which improves the probability of a valid function name and valid JSON argument values.
- Speed: Local greedy decoding is used for generation. It is slower than a direct API call but keeps all computation local and deterministic.
- Reliability: The system catches and reports generation failures, schema mismatches, and invalid JSON.

## Challenges Faced

- Replacing external API-based function calling with a local SDK required building a token-level decoder.
- Ensuring the model did not rely on unstructured text output meant the decoder had to validate JSON prefixes continuously.
- Balancing flexibility and safety required a simple but robust prefix validator for JSON values.

## Testing Strategy

- Validate all JSON input/output with Pydantic models.
- Use strict schema validation for required parameters and parameter types.
- Run code through type checking and static analysis.
- Add sample input files under `data/input/` to verify CLI execution.

## Example Usage

### Input Function Definitions

```json
[
  {
    "name": "get_weather",
    "description": "Get the current weather for a city",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {
          "type": "string",
          "description": "The city name"
        }
      },
      "required": ["city"]
    }
  },
  {
    "name": "add_numbers",
    "description": "Add two numbers",
    "parameters": {
      "type": "object",
      "properties": {
        "a": {"type": "integer"},
        "b": {"type": "integer"}
      },
      "required": ["a", "b"]
    }
  }
]
```

### Input Prompts

```json
[
  {"prompt": "What's the weather like in Tokyo?"},
  {"prompt": "Add 15 and 27"}
]
```

### Expected Output

```json
[
  {
    "prompt": "What's the weather like in Tokyo?",
    "function_call": {
      "name": "get_weather",
      "arguments": {
        "city": "Tokyo"
      }
    }
  },
  {
    "prompt": "Add 15 and 27",
    "function_call": {
      "name": "add_numbers",
      "arguments": {
        "a": 15,
        "b": 27
      }
    }
  }
]
```
>>>>>>> refs/remotes/origin/master
