from argparse import ArgumentParser, Namespace
import sys
from src.parser import load_and_validate_inputs
from src.llm import LocalLLM


# Mock/Import SDK Wrapper as specified in callmelaybe.pdf
# try:
#     from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore

# except ImportError:
#     print(f"there is a problem with import {ImportError}")

def parse_args() -> Namespace:

    parser = ArgumentParser(
        prog="python -m src",
        description="A 42 project realised by hgawhari.",
    )

    # Functions definitions
    parser.add_argument(
        '-d', '--functions_definition',
        help='Path of the functions definitions file.',
        default='data/input/functions_definition.json',
        required=False
    )

    # Input file (prompts)
    parser.add_argument(
        '-i', '--input',
        help='Path of the prompt (input) file.',
        default='data/input/function_calling_tests.json',
        required=False
    )

    # Output file
    parser.add_argument(
        '-o', '--output',
        help='Path of the output file.',
        default='data/output/function_calling_result.json',
        required=False
    )

    # Verbose
    parser.add_argument(
        '-v', '--visualize',
        action='store_true',
        help='Activate vizualisation.',
        required=False
    )

    # Model
    parser.add_argument(
        '-m', '--model',
        help='Name of the used model.',
        default='Qwen/Qwen3-0.6B',
        required=False
    )

    # Device
    parser.add_argument(
        '--device',
        help='Physical accelerator (mps, cuda, cpu)',
        default='cpu',
        required=False
    )

    return parser.parse_args()


def main():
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
