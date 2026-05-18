"""Constrained decoder for local SDK-based function calling."""

import json
from typing import Any, Dict, List, Optional

from src.llm.llm_wrapper import LLMWrapper
from src.models.function_definitions import FunctionDefinition, FunctionDefinitions
from src.models.output_schema import FunctionCall
from src.utils.errors import LLMError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class ConstrainedDecoder:
    """Decoder that generates function calls using token-level constraints."""

    FUNCTION_TOP_K = 64
    VALUE_TOP_K = 256
    MAX_PARAMETER_TOKENS = 256

    def __init__(self, llm: LLMWrapper, function_definitions: FunctionDefinitions) -> None:
        self.llm = llm
        self.function_definitions = function_definitions

    def extract_function_call(self, prompt: str) -> FunctionCall:
        """Extract a function call from a user prompt using constrained decoding."""
        if not self.function_definitions.functions:
            raise LLMError("No function definitions available")

        function_name = self._generate_function_name(prompt)
        function_def = self.function_definitions.get_function(function_name)
        if function_def is None:
            raise LLMError(f"Unknown function selected by model: {function_name}")

        arguments: Dict[str, Any] = {}
        if function_def.parameters is not None:
            for parameter_name in function_def.parameters.required:
                property_def = function_def.parameters.properties.get(parameter_name)
                if property_def is None:
                    raise LLMError(f"Missing parameter schema for required property: {parameter_name}")
                arguments[parameter_name] = self._generate_parameter_value(
                    prompt, parameter_name, property_def.type
                )

        logger.info("Generated function call: %s %s", function_name, arguments)
        return FunctionCall(name=function_name, arguments=arguments)

    def _generate_function_name(self, prompt: str) -> str:
        function_names = self.function_definitions.function_names
        if not function_names:
            raise LLMError("No function names available for selection")

        context = (
            f"User prompt: {prompt}\n"
            f"Available functions: {', '.join(function_names)}\n"
            "Choose exactly one function name from the list above. Output only the function name without quotes."
        )
        prefix_ids = self.llm.encode(context)
        generated_ids: List[int] = []
        current_name = ""

        while True:
            logits = self.llm.get_logits_from_input_ids(prefix_ids + generated_ids)
            next_token_id = self._select_next_function_token(current_name, logits)
            if next_token_id is None:
                raise LLMError("Unable to select a valid function name token")

            generated_ids.append(next_token_id)
            current_name = self.llm.decode(generated_ids)
            if self._is_complete_function_name(current_name):
                return current_name.strip()

            if len(generated_ids) > max(len(name) for name in function_names) + 20:
                raise LLMError("Function name generation exceeded length limit")

    def _select_next_function_token(self, current_name: str, logits: list[float]) -> Optional[int]:
        top_candidates = sorted(range(len(logits)), key=lambda token_id: logits[token_id], reverse=True)[: self.FUNCTION_TOP_K]

        best_id: Optional[int] = None
        for token_id in top_candidates:
            token_text = self.llm.decode([token_id])
            candidate_name = current_name + token_text
            if self._is_valid_function_name_prefix(candidate_name):
                best_id = token_id
                break

        return best_id

    def _is_valid_function_name_prefix(self, text: str) -> bool:
        stripped = text.strip()
        for name in self.function_definitions.function_names:
            if name.startswith(stripped):
                return True
        return False

    def _is_complete_function_name(self, text: str) -> bool:
        return text.strip() in self.function_definitions.function_names

    def _generate_parameter_value(self, prompt: str, parameter_name: str, parameter_type: str) -> Any:
        type_hint = parameter_type or "string"
        context = (
            f"User prompt: {prompt}\n"
            f"Parameter: {parameter_name}\n"
            f"Expected type: {type_hint}\n"
            "Output exactly one valid JSON value for the requested parameter."
        )
        prefix_ids = self.llm.encode(context)
        generated_text = ""
        generated_ids: List[int] = []

        for _ in range(self.MAX_PARAMETER_TOKENS):
            logits = self.llm.get_logits_from_input_ids(prefix_ids + generated_ids)
            next_token_id = self._select_next_value_token(generated_text, logits)
            if next_token_id is None:
                raise LLMError(f"Cannot generate a valid JSON token for parameter {parameter_name}")

            next_token_text = self.llm.decode([next_token_id])
            if not generated_text and next_token_text.isspace():
                generated_ids.append(next_token_id)
                continue

            candidate_text = generated_text + next_token_text
            if not self._is_valid_json_prefix(candidate_text):
                continue

            generated_text = candidate_text
            generated_ids.append(next_token_id)

            if self._is_complete_json_value(generated_text, type_hint):
                try:
                    value = json.loads(generated_text)
                except json.JSONDecodeError as exc:
                    raise LLMError(f"Failed to parse generated value for {parameter_name}: {exc}") from exc
                return self._cast_value(value, type_hint)

        raise LLMError(f"Unable to generate a complete JSON value for parameter {parameter_name}")

    def _select_next_value_token(self, current_text: str, logits: list[float]) -> Optional[int]:
        top_candidates = sorted(range(len(logits)), key=lambda token_id: logits[token_id], reverse=True)[: self.VALUE_TOP_K]

        for token_id in top_candidates:
            token_text = self.llm.decode([token_id])
            if not current_text and token_text.isspace():
                continue
            if current_text + token_text and self._is_valid_json_prefix(current_text + token_text):
                return token_id

        return None

    def _is_valid_json_prefix(self, text: str) -> bool:
        if not text:
            return True
        if text[0] not in "\"-0123456789tfn[{":
            return False

        stack: List[str] = []
        in_string = False
        escape = False

        for char in text:
            if in_string:
                if escape:
                    escape = False
                    continue
                if char == "\\":
                    escape = True
                    continue
                if char == "\"":
                    in_string = False
                    continue
                if ord(char) < 0x20:
                    return False
                continue

            if char.isspace():
                continue
            if char == "\"":
                in_string = True
                continue
            if char in "[{":
                stack.append(char)
                continue
            if char in "]}":
                if not stack:
                    return False
                top = stack.pop()
                if (top == "{" and char != "}") or (top == "[" and char != "]"):
                    return False
                continue
            if char in ":,":
                continue
            if char in "-0123456789":
                continue
            if char in "tfn":
                continue
            return False

        if in_string and escape:
            return False
        return True

    def _is_complete_json_value(self, text: str, expected_type: str) -> bool:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return False

        return self._matches_expected_type(value, expected_type)

    def _matches_expected_type(self, value: Any, expected_type: str) -> bool:
        if expected_type == "string":
            return isinstance(value, str)
        if expected_type == "integer":
            return isinstance(value, int) and not isinstance(value, bool)
        if expected_type == "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        if expected_type == "boolean":
            return isinstance(value, bool)
        if expected_type == "object":
            return isinstance(value, dict)
        if expected_type == "array":
            return isinstance(value, list)
        return True

    def _cast_value(self, value: Any, expected_type: str) -> Any:
        if expected_type == "integer" and isinstance(value, float) and value.is_integer():
            return int(value)
        return value
