# Call Me Maybe - AI Function Calling System

A Python application that uses Large Language Models (LLMs) to automatically determine which functions to call based on natural language prompts, and extract the appropriate parameters.

## Features

- **Function Definition Loading**: Load function definitions from JSON files
- **LLM Integration**: Uses OpenAI's GPT models for function selection
- **Parameter Extraction**: Automatically extracts and validates function parameters
- **Batch Processing**: Process multiple prompts in a single run
- **Error Handling**: Comprehensive error handling and validation
- **CLI Interface**: Command-line interface with flexible options

## Installation

### Prerequisites

- Python 3.11+
- OpenAI API key

### Setup

1. Clone or download the project
2. Install dependencies:

```bash
uv sync
```

3. Set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

## Usage

### Basic Usage

```bash
uv run python -m src \
  --functions-definition data/input/functions_definition.json \
  --input data/input/function_calling_test.json \
  --output data/output/function_calls.json
```

### Command Line Options

- `--functions-definition`: Path to JSON file containing function definitions (required)
- `--input`: Path to JSON file containing prompts to process (required)
- `--output`: Path where results will be saved (required)
- `--model`: OpenAI model to use (default: gpt-4o-mini)
- `--api-key`: OpenAI API key (can also be set via OPENAI_API_KEY env var)
- `--verbose, -v`: Enable verbose logging

### Input File Formats

#### Function Definitions (`functions_definition.json`)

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
  }
]
```

#### Input Prompts (`function_calling_test.json`)

```json
[
  {
    "prompt": "What's the weather like in Tokyo?"
  }
]
```

### Output Format

The output is saved as a JSON array of results:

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
  }
]
```

If an error occurs, the result will include an `error` field instead of `function_call`.

## Architecture

### Core Components

- **IOManager**: Handles loading/saving JSON files
- **LLMWrapper**: Interfaces with OpenAI API
- **FunctionSelector**: Uses LLM to select appropriate functions
- **ArgumentExtractor**: Validates function parameters
- **ConstrainedDecoder**: Parses LLM responses for function calls

### Data Flow

1. Load function definitions and prompts
2. For each prompt:
   - Send prompt + available functions to LLM
   - LLM responds with function call
   - Extract and validate function call
   - Save result
3. Write all results to output file

## Development

### Project Structure

```
src/
├── cli.py                 # Command-line interface
├── io_manager.py          # Input/output operations
├── __main__.py           # Main entry point
├── models/               # Data models
│   ├── function_definitions.py
│   ├── output_schema.py
│   └── prompt_request.py
├── engine/               # Core business logic
│   ├── argument_extractor.py
│   └── function_selector.py
├── llm/                  # LLM integration
│   ├── constrained_decoder.py
│   ├── llm_wrapper.py
│   └── tokenizer_utils.py
└── utils/                # Utilities
    ├── errors.py
    └── logging_utils.py
```

### Running Tests

```bash
uv run pytest
```

### Code Quality

```bash
# Format code
uv run ruff format .

# Lint code
uv run ruff check .

# Type checking
uv run mypy .
```

## Examples

### Example 1: Weather Query

**Input Prompt**: "What's the weather in Paris?"

**Expected Output**:
```json
{
  "prompt": "What's the weather in Paris?",
  "function_call": {
    "name": "get_weather",
    "arguments": {
      "city": "Paris"
    }
  }
}
```

### Example 2: Math Operation

**Input Prompt**: "Add 15 and 27"

**Expected Output**:
```json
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
```

## Error Handling

The system handles various error conditions:

- Invalid JSON files
- Missing required parameters
- Unknown functions
- LLM API failures
- Network timeouts

Errors are logged and included in the output with descriptive messages.

## Limitations

- Currently only supports OpenAI models
- Function parameters are validated for basic types only
- No support for nested function calls
- Requires internet connection for LLM API calls

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Run the linters: `make lint`
6. Submit a pull request

## License

This project is open source. See LICENSE file for details.
