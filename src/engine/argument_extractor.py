"""Argument extractor for validating and extracting function arguments."""

from typing import Any, Dict

from src.models.function_definitions import FunctionDefinition, FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.utils.errors import ValidationError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ArgumentExtractor:
    """Extracts and validates function arguments."""

    def __init__(self, function_definitions: FunctionDefinitions) -> None:
        """Initialize argument extractor."""
        self.functions = {func.name: func for func in function_definitions.functions}

    def validate_and_extract(self, function_call: FunctionCall) -> FunctionCall:
        """Validate function call and extract arguments."""
        func_def = self.functions.get(function_call.name)
        if not func_def:
            raise ValidationError(f"Unknown function: {function_call.name}")

        if not func_def.parameters:
            # No parameters required
            return function_call

        # Check required parameters
        required = set(func_def.parameters.required)
        provided = set(function_call.arguments.keys())

        missing = required - provided
        if missing:
            raise ValidationError(f"Missing required parameters: {missing}")

        # Validate parameter types (basic validation)
        properties = func_def.parameters.properties
        for param_name, param_value in function_call.arguments.items():
            if param_name in properties:
                expected_type = properties[param_name].type
                if not self._validate_type(param_value, expected_type):
                    raise ValidationError(
                        f"Parameter {param_name} has wrong type. Expected {expected_type}, got {type(param_value)}"
                    )

        logger.info(f"Validated function call: {function_call.name}")
        return function_call

    def _validate_type(self, value: Any, expected_type: str) -> bool:
        """Basic type validation."""
        if expected_type == "string":
            return isinstance(value, str)
        elif expected_type == "integer":
            return isinstance(value, int)
        elif expected_type == "number":
            return isinstance(value, (int, float))
        elif expected_type == "boolean":
            return isinstance(value, bool)
        elif expected_type == "array":
            return isinstance(value, list)
        elif expected_type == "object":
            return isinstance(value, dict)
        else:
            # Unknown type, accept anything
            return True
