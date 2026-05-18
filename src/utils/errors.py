"""Custom exceptions for the project."""


class CallMeMaybeError(Exception):
    """Base exception for the project."""
    pass


class FileNotFoundError(CallMeMaybeError):
    """File not found."""
    pass


class InvalidJSONError(CallMeMaybeError):
    """Invalid JSON format."""
    pass


class LLMError(CallMeMaybeError):
    """LLM API error."""
    pass


class ValidationError(CallMeMaybeError):
    """Validation error."""
    pass
