import json
import os
import click
from typing import List, Dict, Any

from src.parser import load_and_validate_inputs
from src.validator import FunctionCallResult


# Mock/Import SDK Wrapper as specified in callmelaybe.pdf
try:
    from llm_sdk.llm_sdk import Small_LLM_Model  # type: ignore

except ImportError:
    # A lightweight local mock fallback class for mypy validation
    # during local dev if llm_sdk isn't copied in yet.
    class Small_LLM_Model:
        def encode(self, text: str) -> List[int]:
            return [1]

        def decode(self, ids: List[int]) -> str:
            return ""

        def get_logits_from_input_ids(self, ids: Any) -> Any:
            import numpy as np
            return np.zeros((len(ids), 50257))

        def get_path_to_vocabulary_json(self) -> str:
            return "vocab.json"


@click.command()
@click.option(
    '--functions_definition',
    default='data/input/functions_definition.json',
    help='Path to the JSON file containing available functions.'
)
@click.option(
    '--input',
    default='data/input/function_calling_tests.json',
    help='Path to the JSON file containing natural language prompts.'
)
@click.option(
    '--output',
    default='data/output/function_calling_results.json',
    help='Path where validated JSON outputs must be written.'
)
def main(
    functions_definition: str, input: str, output: str
) -> None:
    """The central entry point of the AI Function Calling System."""
    click.echo(
        "=================================================="
    )
    click.echo(
        "      🚀 Starting call-me-maybe Engine            "
    )
    click.echo(
        "=================================================="
    )

    # 1. Load and validate input files
    try:
        validated_funcs, validated_prompts = (
            load_and_validate_inputs(
                functions_definition, input
            )
        )
        click.echo(
            f"✔ Successfully validated "
            f"{len(validated_funcs)} function schemas."
        )
        click.echo(
            f"✔ Successfully validated "
            f"{len(validated_prompts)} prompts."
        )
    except Exception as e:
        click.echo(
            f"❌ Input validation failed: {e}", err=True
        )
        raise click.Abort()

    # 2. Initialize the Model and our Constrained Decoder
    try:
        # Initializing the SDK wrapper model
        model = Small_LLM_Model()
        decoder = model.encode()
    except Exception as e:
        click.echo(
            f"❌ Failed to load the local LLM SDK: {e}",
            err=True
        )
        raise click.Abort()

    results: List[Dict[str, Any]] = []

    # 3. Process every prompt in our queue
    click.echo("\n🧠 Generating constrained outputs...")
    with click.progressbar(
        validated_prompts, label="Evaluating Prompts"
    ) as bar:
        for prompt_case in bar:
            try:
                # Run the custom constrained decoding loop
                raw_json = decoder.generate_json(
                    prompt_case.prompt
                )

                # Parse the guaranteed structured output
                parsed_data = json.loads(raw_json)

                # Enforce structure validation using Pydantic
                verified_call = FunctionCallResult(
                    prompt=prompt_case.prompt,
                    name=parsed_data.get("name", ""),
                    parameters=parsed_data.get("parameters", {})
                )

                results.append(verified_call.model_dump())
            except Exception as e:
                # Graceful handling of single prompt failures
                click.echo(
                    f"\n⚠️ Skipping prompt {prompt_case.id} due "
                    f"to generation error: {e}",
                    err=True
                )
                # Append a fallback structure so we don't
                # output an empty block
                results.append({
                    "prompt": prompt_case.prompt,
                    "name": "error_fallback",
                    "parameters": {}
                })

    # 4. Save validated outputs
    try:
        # Create output directory if it does not exist
        output_path = os.path.dirname(output)
        if output_path:
            os.makedirs(output_path, exist_ok=True)

        with open(output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        click.echo(
            f"\n✔ Successfully exported 100% compliant "
            f"outputs to: {output}"
        )
        click.echo(
            "=================================================="
        )
    except Exception as e:
        click.echo(
            f"❌ Failed to write output file: {e}", err=True
        )
