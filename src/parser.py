from __future__ import annotations

from pathlib import Path
from typing import Any

from .utils import load_json


def load_function_definitions(path: Path) -> list[dict[str, Any]]:
    return load_json(path)


def load_function_calling_tests(path: Path) -> list[dict[str, Any]]:
    return load_json(path)
