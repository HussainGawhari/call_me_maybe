"""Function definitions models."""

from typing import Any, Dict, List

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

    def to_openai_tools(self) -> List[Dict[str, Any]]:
        """Convert to OpenAI tools format."""
        tools = []
        for func in self.functions:
            tool = {
                "type": "function",
                "function": {
                    "name": func.name,
                    "description": func.description or "",
                }
            }
            if func.parameters:
                tool["function"]["parameters"] = func.parameters.model_dump()
            tools.append(tool)
        return tools
