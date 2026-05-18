"""Function definitions models."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class ParameterProperty(BaseModel):
    """A parameter property definition."""

    type: str
    description: str | None = None


class FunctionParameters(BaseModel):
    """Function parameters definition."""

    type: str = "object"
    properties: Dict[str, ParameterProperty] = Field(default_factory=dict)
    required: List[str] = Field(default_factory=list)


class FunctionDefinition(BaseModel):
    """A function definition."""

    name: str
    description: str | None = None
    parameters: FunctionParameters | None = None


class FunctionDefinitions(BaseModel):
    """List of function definitions."""

    functions: List[FunctionDefinition] = Field(default_factory=list)

    @classmethod
    def from_json(cls, data: List[Dict[str, Any]]) -> "FunctionDefinitions":
        """Create from JSON data."""
        functions = [FunctionDefinition(**func) for func in data]
        return cls(functions=functions)

    @property
    def function_names(self) -> List[str]:
        """Return all function names."""
        return [func.name for func in self.functions]

    def get_function(self, name: str) -> Optional[FunctionDefinition]:
        """Return a function definition by name."""
        for func in self.functions:
            if func.name == name:
                return func
        return None
