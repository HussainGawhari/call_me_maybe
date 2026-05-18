"""Tokenizer utilities."""

import json
from typing import Any, Dict


def parse_json_arguments(arguments_str: str) -> Dict[str, Any]:
    """Parse JSON string arguments."""
    try:
        return json.loads(arguments_str)
    except json.JSONDecodeError:
        # Try to fix common issues
        fixed_str = arguments_str.strip()
        if not fixed_str.startswith("{"):
            fixed_str = "{" + fixed_str
        if not fixed_str.endswith("}"):
            fixed_str = fixed_str + "}"
        try:
            return json.loads(fixed_str)
        except json.JSONDecodeError:
            raise ValueError(f"Invalid JSON arguments: {arguments_str}")
