 *This project has been created as part of the 42 curriculum by ghawhari.*

 Call Me Maybe — AI Function Calling Engine

## Description

Call Me Maybe is a lightweight function-calling engine built on top of a small language model (**Qwen/Qwen3-0.6B**).

The goal of the project is to transform natural language prompts into structured function calls with valid arguments following a predefined schema.

Small language models often struggle with structured outputs, producing invalid formats or incorrect parameter types. To address this, the system combines:

* Greedy token generation
* Prefix-based function selection
* Post-processing validation (regex for numeric extraction)
* Structured prompting

Rather than implementing full constrained decoding at the logit level, the system relies on **incremental decoding and heuristic filtering** to guide the model toward valid outputs.


## Instructions

### Installation

```bash
make install
```

or

```bash
uv sync
```

---

### Run the project

```bash
make run
```

or

```bash
uv run python -m src
```

---

### Custom execution

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calls.json \
  --model Qwen/Qwen3-0.6B
```

---

### Makefile commands

```bash
make install   # install dependencies
make run       # run project
make debug     # run with debugger
make lint      # run static analysis
make clean     # remove cache files
make fclean    # remove virtual environments
```

---

### CLI Arguments

| Argument                       | Description          | Default                                  |
| ------------------------------ | -------------------- | ---------------------------------------- |
| `-d`, `--functions_definition` | Function schema file | `data/input/functions_definition.json`   |
| `-i`, `--input`                | Input prompts        | `data/input/function_calling_tests.json` |
| `-o`, `--output`               | Output file          | `data/output/function_calls.json`        |
| `-m`, `--model`                | Model name           | `Qwen/Qwen3-0.6B`                        |

---

## Algorithm Explanation

This project implements a function-calling pipeline using a small language model with structured control mechanisms.

The system is based on greedy decoding and heuristic constraints, rather than true logit-level constrained decoding.

---

### 1. Function Selection (Prefix Filtering)

Function selection is performed incrementally.

At each step:

* The model generates tokens using greedy decoding
* Tokens are appended to a function name prefix
* Candidate functions are filtered using prefix matching:

```python
function["name"].startswith(current_prefix)
```

If only one function remains, it is selected.

Otherwise, the system continues expanding the prefix until a decision is made.

This creates a deterministic narrowing of candidate functions without modifying model logits.

---

### 2. Token Generation Strategy

The model uses greedy decoding:

* At each step, the highest-probability token is selected
* No sampling temperature is used
* Tokens are appended sequentially

This ensures deterministic and fast generation, suitable for small models.

---

### 3. Parameter Generation

Parameters are generated according to their declared type.

---

#### Numeric parameters

* The model generates free-form text
* A regex is used to extract the first valid number:

```python
re.search(r"[-+]?\d*\.\d+|\d+", text)
```

This is a post-processing step and not constrained decoding.

---

#### String parameters

* Tokens are generated sequentially until a newline or limit is reached
* Output is truncated at newline if present
* No token-level constraints are applied

---

### 4. Output Validation

The system relies on:

* Structured prompting
* Prefix-based filtering for function selection
* Regex-based numeric extraction
* Simple stopping conditions for strings

No logit masking or FSM-based decoding is used.

---

## Design Decisions

### Sequential Function Narrowing

Instead of selecting a function in one step, the system gradually narrows candidates using prefix matching. This improves robustness for small models.

---

### Greedy Decoding

The model always selects the most likely next token, ensuring:

* Deterministic output
* Low latency
* Reduced computational cost

---

### Post-processing for numbers

Regex extraction is used to stabilize numeric outputs from free-form generation.

---

### Simplicity over complexity

The system avoids:

* Logit masking
* External decoding frameworks
* Complex state-machine decoding

in favor of a lightweight and interpretable pipeline.

---

## Performance Characteristics

### Strengths

* Fast inference (greedy decoding only)
* Simple architecture
* Works with small models
* No heavy dependencies

---

### Limitations

* No true constrained decoding at the logit level
* Function selection is heuristic, not semantic
* Numeric extraction depends on regex post-processing
* Model may choose incorrect functions for ambiguous prompts

---

## Important Clarification

This implementation is not a constrained decoding or FSM-based system.

 A greedy decoding pipeline with prefix filtering and post-processing validation.

---

## Challenges Faced

### Prefix ambiguity

Small models often produce similar token sequences across unrelated functions. Prefix filtering helps but does not fully solve semantic ambiguity.

---

### Small model instability

Models under 1B parameters often fail to consistently follow structured output formats, requiring post-processing heuristics.

---

### Numeric extraction reliability

Free-form numeric outputs required regex-based recovery to ensure usable values.

---

## Testing Strategy

### Schema validation

All outputs were validated using structured schema definitions to ensure correct format.

---

### Edge cases

Testing included:

* Empty parameters
* Numeric values
* Boolean values
* Long strings
* Multiple function definitions
* Similar function prefixes

---

### Stress testing

Large batches of prompts were executed to verify stability and consistency under load.

---

## Example Usage

### Input

```json
{
  "prompt": "Add 5 and 7"
}
```

---

### Function definition

```json
{
  "name": "fn_add_numbers",
  "parameters": {
    "a": "integer",
    "b": "integer"
  }
}
```

---

### Output

```json
{
  "prompt": "Add 5 and 7",
  "name": "fn_add_numbers",
  "arguments": {
    "a": 5,
    "b": 7
  }
}
```

---

## Resources

### References

* Hugging Face Transformers Documentation
* Hugging Face Tokenizers Documentation
* Pydantic Documentation
* Basic Finite State Machine concepts (for design inspiration)

---

### AI Usage

AI tools were used for:

* Debugging decoding logic
* Reviewing architecture decisions
* Improving documentation clarity
* Explaining tokenizer behavior


