"""Command line interface."""

import sys
from pathlib import Path

import click

from src.engine.argument_extractor import ArgumentExtractor
from src.engine.function_selector import FunctionSelector
from src.io_manager import IOManager
from src.llm.llm_wrapper import LLMWrapper
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCallResult, FunctionCallResults
from src.models.prompt_request import PromptRequests
from src.utils.errors import CallMeMaybeError
from src.utils.logging_utils import get_logger, setup_logging

logger = get_logger(__name__)


@click.command()
@click.option(
    "--functions_definition",
    "--functions-definition",
    "functions_file",
    default=Path("data/input/functions_definition.json"),
    type=click.Path(path_type=Path),
    help="Path to functions definition JSON file",
)
@click.option(
    "--input",
    "input_file",
    default=Path("data/input/function_calling_tests.json"),
    type=click.Path(path_type=Path),
    help="Path to input prompts JSON file",
)
@click.option(
    "--output",
    "output_file",
    default=Path("data/output/function_calls.json"),
    type=click.Path(path_type=Path),
    help="Path to output JSON file",
)
@click.option(
    "--model-name",
    default="Qwen/Qwen3-0.6B",
    help="Local SDK model identifier to use",
)
@click.option(
    "--device",
    default=None,
    help="Device to run the local model on (cpu, cuda, mps)",
)
@click.option(
    "--verbose",
    "-v",
    is_flag=True,
    help="Enable verbose logging",
)
def main(
    functions_file: Path,
    input_file: Path,
    output_file: Path,
    model_name: str,
    device: str | None,
    verbose: bool,
) -> None:
    """Call Me Maybe - AI Function Calling System.

    This tool reads function definitions and prompts, uses an LLM to determine
    which functions to call, and saves the results.
    """
    # Setup logging
    log_level = "DEBUG" if verbose else "INFO"
    setup_logging(log_level)

    try:
        # Initialize components
        io_manager = IOManager()
        llm_wrapper = LLMWrapper(model_name=model_name, device=device)

        # Load data
        logger.info("Loading function definitions...")
        functions = io_manager.load_function_definitions(functions_file)

        logger.info("Loading prompt requests...")
        prompts = io_manager.load_prompt_requests(input_file)

        # Initialize processors
        function_selector = FunctionSelector(llm_wrapper, functions)
        argument_extractor = ArgumentExtractor(functions)

        # Process prompts
        results = FunctionCallResults()

        for request in prompts.requests:
            logger.info(f"Processing prompt: {request.prompt[:50]}...")

            try:
                # Select function
                function_call = function_selector.select_function(request.prompt)

                if function_call:
                    # Validate arguments
                    validated_call = argument_extractor.validate_and_extract(function_call)
                    result = FunctionCallResult(
                        prompt=request.prompt,
                        function_call=validated_call,
                    )
                else:
                    result = FunctionCallResult(
                        prompt=request.prompt,
                        error="No function call generated",
                    )

            except CallMeMaybeError as e:
                logger.error(f"Error processing prompt: {e}")
                result = FunctionCallResult(
                    prompt=request.prompt,
                    error=str(e),
                )

            results.results.append(result)

        # Save results
        logger.info("Saving results...")
        io_manager.save_results(results, output_file)

        logger.info(f"Processed {len(results.results)} prompts successfully")

    except CallMeMaybeError as e:
        logger.error(f"Application error: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
