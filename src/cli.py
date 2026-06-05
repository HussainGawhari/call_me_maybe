import argparse
import json
import os
import sys
from typing import List, Dict, Any

from src.parser import load_and_validate_inputs
from src.validator import FunctionCallResult
from src.llm import LocalLLM


# Mock/Import SDK Wrapper as specified in callmelaybe.pdf
# try:
#     from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore

# except ImportError:
#     print(f"there is a problem with import {ImportError}")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Function Calling System"
    )

    parser.add_argument(
        "--functions_definition",
        default="data/input/functions_definition.json",
        help="Path to the JSON file containing available functions.",
    )

    parser.add_argument(
        "--input",
        default="data/input/function_calling_tests.json",
        help="Path to the JSON file containing natural language prompts.",
    )

    parser.add_argument(
        "--output",
        default="data/output/function_calling_results.json",
        help="Path where validated JSON outputs must be written.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("==================================================")
    print("      🚀 Starting call-me-maybe Engine            ")
    print("==================================================")

    # 1. Load and validate input files
    try:
        validated_funcs, validated_prompts = (
            load_and_validate_inputs(
                args.functions_definition,
                args.input,
            )
        )

        print(
            f"✔ Successfully validated "
            f"{len(validated_funcs)} function schemas."
        )
        print(
            f"✔ Successfully validated "
            f"{len(validated_prompts)} prompts."
        )

    except Exception as e:
        print(
            f"❌ Input validation failed: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    # 2. Initialize the Model and our Constrained Decoder
    try:
        model = LocalLLM()
        if validated_prompts:
            prompt_text = validated_prompts[0].prompt
            tokens, input_id = model.tokenize(prompt_text)
            print(tokens)
            print(input_id)

    except Exception as e:
        print(
            f"❌ Failed to load the local LLM SDK: {e}",
            file=sys.stderr,
        )
        sys.exit(1)
