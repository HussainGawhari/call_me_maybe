"""LLM wrapper for the local SDK-based model."""

import importlib
from typing import Any, List, cast

from src.utils.errors import LLMError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class LLMWrapper:
    """Wrapper for the local SDK model."""

    def __init__(self, model_name: str = "Qwen/Qwen3-0.6B", device: str | None = None) -> None:
        """Initialize the local LLM wrapper."""
        self.model_name = model_name
        self.device = device
        self._sdk_model: Any = self._load_sdk_model()

    def _load_sdk_model(self) -> Any:
        try:
            sdk_module = importlib.import_module("llm_sdk.llm_sdk")
            Small_LLM_Model = getattr(sdk_module, "Small_LLM_Model")
        except Exception as exc:
            logger.error("Failed to import local llm_sdk package")
            raise LLMError(
                "Unable to load local llm_sdk. Ensure the SDK package is installed and available on PYTHONPATH."
            ) from exc

        try:
            return Small_LLM_Model(model_name=self.model_name, device=self.device)
        except Exception as exc:
            logger.error("Failed to initialize the local LLM model")
            raise LLMError(
                "Unable to initialize the local LLM model from llm_sdk. Check model_name and local environment."
            ) from exc

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs."""
        tensor = self._sdk_model.encode(text)
        if hasattr(tensor, "tolist"):
            token_ids = tensor.tolist()
        else:
            token_ids = list(tensor)

        if token_ids and isinstance(token_ids[0], list):
            token_ids = token_ids[0]

        return [int(item) for item in token_ids]

    def decode(self, token_ids: list[int]) -> str:
        """Decode token IDs into text."""
        return cast(str, self._sdk_model.decode(token_ids))

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return logits for the next token."""
        try:
            return cast(list[float], self._sdk_model.get_logits_from_input_ids(input_ids))
        except Exception as exc:
            logger.error("Local SDK failed to return logits")
            raise LLMError("Error from local SDK while computing logits") from exc

