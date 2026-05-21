
from __future__ import annotations

from typing import Any


def validate_function_definitions(definitions: list[dict[str, Any]]) -> None:
    if not isinstance(definitions, list):
        raise ValueError("Function definitions must be a list of objects.")
    for definition in definitions:
        if not isinstance(definition, dict):
            raise ValueError("Each function definition must be a dict.")
        if "name" not in definition or "parameters" not in definition:
            raise ValueError("Each function definition must include 'name' and 'parameters'.")


def validate_function_calling_tests(items: list[dict[str, Any]]) -> None:
    if not isinstance(items, list):
        raise ValueError("Function calling tests must be a list of objects.")
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("Each test item must be a dict.")
        if "prompt" not in item:
            raise ValueError("Each test item must include a 'prompt'.")
