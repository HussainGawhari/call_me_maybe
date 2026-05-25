
from pathlib import Path
from typing import Tuple
import json

from pydantic import ValidationError


# Import the models we created above
from src.validator import (
        FunctionDefinition,
        SingleTestPrompt,
        TestPromptsList,
        FunctionCallResult
)


def load_and_validate_inputs(
        functions_path: str,
        tests_path: str
        ) -> Tuple[list[FunctionDefinition], list[SingleTestPrompt]]:
    """Loads input JSON files and strictly validates them using Pydantic.

        Handles exceptions gracefully to prevent program crashes.
    """
    # 1. Validate paths exist
    fn_file = Path(functions_path)
    test_file = Path(tests_path)

    if not fn_file.exists() or not test_file.exists():
        raise FileNotFoundError("One or both input paths do not exist.")

    try:
        # 2. Load and parse Function Definitions
        with open(fn_file, "r", encoding="utf-8") as f:
            raw_functions = json.load(f)

        validate_function = FunctionDefinition.model_validate
        validated_functions = [validate_function(obj) for obj in raw_functions]

        """
        If your JSON is a top-level list [ {...}, {...} ], map it
        through a list comprehension
        or use TypeAdapter. We manually validate each object in the list here:
        validated_functions = [FunctionDefinition.model_validate(obj) for
        obj in raw_functions]
        """

        with open(test_file, "r", encoding="utf-8") as f:
            raw_tests = json.load(f)

        validate_test = SingleTestPrompt.model_validate
        validated_tests = [validate_test(obj) for obj in raw_tests]

        # Assign sequential IDs to prompt cases when not provided.
        for idx, prompt_case in enumerate(validated_tests, start=1):
            if prompt_case.id is None:
                prompt_case.id = idx

        return validated_functions, validated_tests

    except json.JSONDecodeError as e:
        print(f"[CRITICAL ERROR] Failed to parse file as valid JSON: {e}")
        raise
    except ValidationError as e:
        print(f"[CRITICAL ERROR] Input file schema layout is invalid:\n{e}")
        raise
