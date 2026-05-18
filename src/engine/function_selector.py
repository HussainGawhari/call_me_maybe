"""Function selector for choosing appropriate functions."""

from typing import List

from src.llm.llm_wrapper import LLMWrapper
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.llm.constrained_decoder import ConstrainedDecoder
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class FunctionSelector:
    """Selects appropriate function for a prompt."""

    def __init__(self, llm_wrapper: LLMWrapper, function_definitions: FunctionDefinitions) -> None:
        """Initialize function selector."""
        self.llm = llm_wrapper
        self.functions = function_definitions
        self.decoder = ConstrainedDecoder(function_definitions)

    def select_function(self, prompt: str) -> FunctionCall | None:
        """Select function for the given prompt."""
        tools = self.functions.to_openai_tools()

        if not tools:
            logger.warning("No functions available")
            return None

        response = self.llm.call_with_tools(prompt, tools)
        return self.decoder.extract_function_call(response)
