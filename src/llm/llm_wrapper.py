"""LLM wrapper for OpenAI API."""

import os
from typing import Any, Dict, List

from openai import OpenAI
from openai.types.chat import ChatCompletion

from src.utils.errors import LLMError
from src.utils.logging_utils import get_logger

logger = get_logger(__name__)


class LLMWrapper:
    """Wrapper for OpenAI LLM API."""

    def __init__(self, api_key: str | None = None, model: str = "gpt-4o-mini") -> None:
        """Initialize LLM wrapper."""
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OpenAI API key not provided")

        self.client = OpenAI(api_key=self.api_key)
        self.model = model

    def call_with_tools(
        self,
        prompt: str,
        tools: List[Dict[str, Any]],
        temperature: float = 0.0,
    ) -> ChatCompletion:
        """Call LLM with tools/function calling."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                tools=tools,
                tool_choice="auto",
                temperature=temperature,
            )
            logger.info(f"LLM call successful for prompt: {prompt[:50]}...")
            return response
        except Exception as e:
            logger.error(f"LLM call failed: {e}")
            raise LLMError(f"LLM API error: {e}")
