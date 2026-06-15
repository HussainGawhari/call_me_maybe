
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, ValidationError


ParameterType = Literal["string", "number", "boolean", "integer", "null"]


class ParameterSchema(BaseModel):
    type: ParameterType


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: Dict[str, ParameterSchema] = Field(default_factory=dict)
    returns: Dict[str, ParameterType] = Field(default_factory=dict)

    @property
    def full_definition(self) -> str:
        """Generate a string representation of the full function definition."""
        params_str = ", ".join(
            f"{name}: {schema.type}" for name, schema in (
                self.parameters.items()
            )
        )
        return f"def {self.name}({params_str}): {self.description}"


class FunctionsList(BaseModel):
    """Root wrapper for parsing the functions array."""
    functions: List[FunctionDefinition]


class SingleTestPrompt(BaseModel):
    """Schema for a single test case prompt."""
    # id: Optional[int] = None
    prompt: str


class TestPromptsList(BaseModel):
    """Root wrapper for parsing the test prompts array."""
    tests: List[SingleTestPrompt]


class FunctionCallResult(BaseModel):
    """Schema ensuring the exact output matching specifications."""
    prompt: str
    name: str
    parameters: Dict[str, Any]


class ValidationErrorWithContext(ValidationError):
    """
    Custom ValidationError that includes additional
    context for better debugging.
    """

    def __init__(
            self,
            errors: List[Any],
            model: Any,
            context: Optional[Any] = None
            ) -> None:
        super().__init__(errors, model)
        self.context = context
