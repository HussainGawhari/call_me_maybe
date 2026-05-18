"""Prompt request models."""

from pydantic import BaseModel


class PromptRequest(BaseModel):
    """A prompt request."""

    prompt: str


class PromptRequests(BaseModel):
    """List of prompt requests."""

    requests: list[PromptRequest] = []

    @classmethod
    def from_json(cls, data: list[dict[str, str]]) -> "PromptRequests":
        """Create from JSON data."""
        requests = [PromptRequest(**item) for item in data]
        return cls(requests=requests)
