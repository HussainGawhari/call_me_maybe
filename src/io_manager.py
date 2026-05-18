"""Input/Output manager for loading and saving data."""

import json
from pathlib import Path
from typing import Any

from src.models.function_definitions import FunctionDefinitions
from src.models.output_schema import FunctionCallResults
from src.models.prompt_request import PromptRequests
from src.utils.errors import FileNotFoundError, InvalidJSONError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class IOManager:
    """Manages input/output operations."""

    def __init__(self) -> None:
        """Initialize IO manager."""
        pass

    def load_json(self, file_path: str | Path) -> Any:
        """Load JSON from file."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            raise InvalidJSONError(f"Invalid JSON in {path}: {e}")

    def save_json(self, data: Any, file_path: str | Path) -> None:
        """Save data as JSON to file."""
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved results to {path}")

    def load_function_definitions(self, file_path: str | Path) -> FunctionDefinitions:
        """Load function definitions from JSON file."""
        data = self.load_json(file_path)
        if not isinstance(data, list):
            raise InvalidJSONError("Function definitions must be a list")
        return FunctionDefinitions.from_json(data)

    def load_prompt_requests(self, file_path: str | Path) -> PromptRequests:
        """Load prompt requests from JSON file."""
        data = self.load_json(file_path)
        if not isinstance(data, list):
            raise InvalidJSONError("Prompt requests must be a list")
        return PromptRequests.from_json(data)

    def save_results(self, results: FunctionCallResults, file_path: str | Path) -> None:
        """Save function call results to JSON file."""
        data = results.to_json()
        self.save_json(data, file_path)
