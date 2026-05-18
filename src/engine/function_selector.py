"""Function selector for choosing appropriate functions."""

from src.llm.llm_wrapper import LLMWrapper
from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.llm.constrained_decoder import ConstrainedDecoder
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class FunctionSelector:
    """Selects an appropriate function for a prompt."""

    def __init__(self, llm_wrapper: LLMWrapper, function_definitions: FunctionDefinitions) -> None:
        self.llm = llm_wrapper
        self.functions = function_definitions
        self.decoder = ConstrainedDecoder(self.llm, function_definitions)

    def select_function(self, prompt: str) -> FunctionCall:
        """Select a function for the given prompt."""
        if not self.functions.functions:
            logger.warning("No functions available")
            raise ValueError("No functions available for selection")

        return self.decoder.extract_function_call(prompt)
