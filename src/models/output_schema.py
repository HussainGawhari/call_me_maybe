"""Output schema models."""

from typing import Any, Dict

from pydantic import BaseModel, Field


class FunctionCall(BaseModel):
    """A function call result."""

    name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


class FunctionCallResult(BaseModel):
    """Result for a prompt with function call."""

    prompt: str
    function_call: FunctionCall | None = None
    error: str | None = None


class FunctionCallResults(BaseModel):
    """List of function call results."""

    results: list[FunctionCallResult] = Field(default_factory=list)

    def to_json(self) -> list[dict[str, Any]]:
        """Convert to JSON serializable format."""
        return [result.model_dump() for result in self.results]
