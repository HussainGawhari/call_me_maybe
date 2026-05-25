
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


ParameterType = Literal["string", "number", "boolean", "integer"]


class ParameterSchema(BaseModel):
    type: ParameterType


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, ParameterSchema] = Field(default_factory=dict)
    returns: Dict[str, ParameterType] = Field(default_factory=dict)


class FunctionsList(BaseModel):
    """Root wrapper for parsing the functions array."""
    functions: List[FunctionDefinition]


class SingleTestPrompt(BaseModel):
    """Schema for a single test case prompt."""
    id: Optional[int] = None
    prompt: str


class TestPromptsList(BaseModel):
    """Root wrapper for parsing the test prompts array."""
    tests: List[SingleTestPrompt]


class FunctionCallResult(BaseModel):
    """Schema ensuring the exact output matching specifications."""
    prompt: str
    name: str
    parameters: Dict[str, Any]
