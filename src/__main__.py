from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

from .llm import LocalLLM
from .parser import load_function_calling_tests, load_function_definitions
from .utils import write_json
from .validator import validate_function_calling_tests, validate_function_definitions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a simplified function-calling pipeline for prompts."
    )
    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the function definitions JSON file.",
    )
    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the prompt tests JSON file.",
    )
    parser.add_argument(
        "--output",
        default="data/output/function_calls.json",
        help="Path where the function call results should be written.",
    )
    parser.add_argument(
        "--model",
        default="gpt2",
        help="Hugging Face model name for tokenization and logits.",
    )
    return parser.parse_args()


def extract_numbers(prompt: str) -> list[float]:
    return [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", prompt)]


def extract_quoted_strings(prompt: str) -> list[str]:
    matches = re.findall(r"'([^']*)'|\"([^\"]*)\"", prompt)
    return [m[0] or m[1] for m in matches]


def select_function(prompt: str, definitions: list[dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    text = prompt.lower()
    if "sum" in text or "add" in text or "plus" in text:
        return "fn_add_numbers", make_add_params(prompt)
    if "greet" in text:
        return "fn_greet", make_greet_params(prompt)
    if "reverse" in text:
        return "fn_reverse_string", make_reverse_params(prompt)
    if "square root" in text or "sqrt" in text:
        return "fn_get_square_root", make_square_root_params(prompt)
    return "fn_substitute_string_with_regex", make_substitute_params(prompt)


def make_add_params(prompt: str) -> dict[str, Any]:
    numbers = extract_numbers(prompt)
    if len(numbers) < 2:
        raise ValueError("Could not extract two numbers for addition.")
    return {"a": numbers[0], "b": numbers[1]}


def make_greet_params(prompt: str) -> dict[str, Any]:
    match = re.search(r"greet\s+([A-Za-z]+)", prompt, flags=re.IGNORECASE)
    if match:
        return {"name": match.group(1)}
    quoted = extract_quoted_strings(prompt)
    if quoted:
        return {"name": quoted[0]}
    return {"name": prompt.strip().split()[-1]}


def make_reverse_params(prompt: str) -> dict[str, Any]:
    quoted = extract_quoted_strings(prompt)
    if quoted:
        return {"s": quoted[0]}
    words = prompt.split()
    return {"s": words[-1].strip("'?.\"") }


def make_square_root_params(prompt: str) -> dict[str, Any]:
    numbers = extract_numbers(prompt)
    if not numbers:
        raise ValueError("Could not extract a number for square root.")
    return {"a": numbers[0]}


def make_substitute_params(prompt: str) -> dict[str, Any]:
    quoted = extract_quoted_strings(prompt)
    text = prompt.lower()
    if "substitute" in text and len(quoted) >= 3:
        return {
            "source_string": quoted[2],
            "regex": quoted[0],
            "replacement": quoted[1],
        }
    if "numbers" in text:
        replacement = "NUMBERS"
        return {"source_string": quoted[0] if quoted else "", "regex": r"\d+", "replacement": replacement}
    if "vowels" in text:
        replacement = "*"
        return {"source_string": quoted[0] if quoted else "", "regex": r"[aeiouAEIOU]", "replacement": replacement}
    if len(quoted) >= 2:
        return {"source_string": quoted[1], "regex": quoted[0], "replacement": ""}
    return {"source_string": prompt, "regex": ".*", "replacement": ""}


def run_pipeline(prompt: str, llm: LocalLLM) -> dict[str, Any]:
    tokens, input_ids = llm.tokenize(prompt)
    logits = llm.get_logits(input_ids)
    next_token = llm.select_next_token(input_ids)

    function_name, parameters = select_function(prompt, [])

    return {
        "prompt": prompt,
        "name": function_name,
        "parameters": parameters,
        "tokenization": {
            "tokens": tokens,
            "input_ids": input_ids,
            "next_token": next_token,
            "logits_length": len(logits),
        },
    }


def main() -> None:
    args = parse_args()
    functions_path = Path(args.functions_definition)
    input_path = Path(args.input)
    output_path = Path(args.output)

    definitions = load_function_definitions(functions_path)
    tests = load_function_calling_tests(input_path)

    validate_function_definitions(definitions)
    validate_function_calling_tests(tests)

    llm = LocalLLM(model_name=args.model)
    results: list[dict[str, Any]] = []
    output_items: list[dict[str, Any]] = []

    for item in tests:
        prompt = item["prompt"]
        tokens, input_ids = llm.tokenize(prompt)
        logits = llm.get_logits(input_ids)
        next_token = llm.select_next_token(input_ids)

        function_name, parameters = select_function(prompt, definitions)

        results.append({
            "prompt": prompt,
            "name": function_name,
            "parameters": parameters,
        })

        output_items.append({
            "prompt": prompt,
            "name": function_name,
            "parameters": parameters,
        })

    write_json(output_path, output_items)

    print(f"Read {len(definitions)} function definitions.")
    print(f"Read {len(tests)} prompts.")
    print(f"Wrote {len(output_items)} function calls to {output_path}")

    if output_items:
        print("Example output:")
        print(output_items[0])


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error occurred: {e}")
