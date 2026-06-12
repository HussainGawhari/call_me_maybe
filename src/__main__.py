import json
import sys

from src.cli import parse_args
from src.parser import load_and_validate_inputs
from src.llm import LocalLLM
from pathlib import Path
from src.llm import ConstrainedDecoding
from src.validator import FunctionCallResult


def main() -> None:
    print("🚀 Starting the function execution process...")
    try:
        args = parse_args()
    except Exception as e:
        print(f'Invalid arguments. Please use --help to get help.'
              f' ({e})', file=sys.stderr)
        exit(1)
    # try to get function definition and prompts
    try:
        validated_funcs, validated_prompts = (
            load_and_validate_inputs(
                args.functions_definition,
                args.input,
            )
        )

    except Exception as e:
        print(
            f" \033[0; 33m❌ Input validation failed: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    try:
        llm = LocalLLM(model_name=args.model, device=args.device)
    except Exception as e:
        print('\033[0;33m Error when loading the model. '
              'Please make sure to provide a correct model name/device. '
              f'Details: {e}', file=sys.stderr)
        exit(1)

    process = ConstrainedDecoding(
        validated_prompts,
        validated_funcs,
        llm
    )
    output: FunctionCallResult = process.process()
    try:
        validation_result = FunctionCallResult.model_validate
        # validated_output = [
        #     validation_result(res).model_dump()
        #     for res in output
        # ]

        validated_output = []

        for res in output:
            if res.get("name") is None:
                continue
            if res.get("name") == "fn_no_match":
                continue

            validated_output.append(
                validation_result(res).model_dump()
            )
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as output_file:
            json.dump(
                validated_output,
                output_file,
                indent=4,
                ensure_ascii=False,
            )
    except Exception as e:
        print('\033[0;31m Could not write to the json output. '
              f'More details: {e}')

    return None


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error occurred: {e}")
