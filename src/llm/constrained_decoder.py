"""Constrained decoder for function calls."""

from typing import Any, Dict, List

from openai.types.chat import ChatCompletion

from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.llm.tokenizer_utils import parse_json_arguments
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ConstrainedDecoder:
    """Decoder for constrained function calling responses."""

    def __init__(self, function_definitions: FunctionDefinitions) -> None:
        """Initialize decoder."""
        self.function_definitions = function_definitions
        self.function_names = {func.name for func in function_definitions.functions}

    def extract_function_call(self, response: ChatCompletion) -> FunctionCall | None:
        """Extract function call from LLM response."""
        try:
            message = response.choices[0].message

            if not message.tool_calls:
                logger.warning("No tool calls in response")
                return None

            # Take the first tool call
            tool_call = message.tool_calls[0]
            function = tool_call.function

            name = function.name
            arguments_str = function.arguments or "{}"

            # Parse arguments
            try:
                arguments = parse_json_arguments(arguments_str)
            except ValueError as e:
                logger.error(f"Failed to parse arguments: {e}")
                return None

            logger.info(f"Extracted function call: {name} with args {arguments}")
            return FunctionCall(name=name, arguments=arguments)

        except Exception as e:
            logger.error(f"Failed to extract function call: {e}")
            return None
