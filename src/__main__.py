import json
import sys
from src.cli import parse_args
from src.parser import load_and_validate_inputs
from src.llm import LocalLLM
from pathlib import Path
from src.PromptProcessor import PromptProcessor


def main() -> None:
    print("🚀 Starting the function execution process...")
    try:
        # This project has been created as part of the 42 curriculum by 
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

    try:
        llm = LocalLLM(model_name=args.model, device=args.device)
    except Exception as e:
        print('\033[0;31m Error when loading the model. '
              'Please make sure to provide a correct model name/device. '
              f'Details: {e}', file=sys.stderr)
        exit(1)

        processor = PromptProcessor(
                validated_prompts[0].prompt,
                validated_funcs,
                llm
        )
    # print(type(validated_prompts))
    print(validated_prompts)

    output = processor.process()
    try:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, 'w') as output_file:
            json.dump(output, output_file)
    except Exception as e:
        print('Could not write to the json output. '
              f'More details: {e}')

    return None


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error occurred: {e}")
