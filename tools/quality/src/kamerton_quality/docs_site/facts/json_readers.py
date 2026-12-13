"""Typed JSON object readers shared across documentation specification views."""

from __future__ import annotations

import json
from pathlib import Path


def load_json_object(path: Path) -> dict[str, object]:
    """Read a JSON file and require a top-level mapping."""
    document = json.loads(path.read_bytes())
    if not isinstance(document, dict):
        raise ValueError("JSON document is not an object: " + path.name)
    return document


def require_string(mapping: dict[str, object], field: str, context: str) -> str:
    """Read a non-blank string field from a JSON mapping or fail closed."""
    value = mapping.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} is missing string field {field}")
    return value


def require_int(mapping: dict[str, object], field: str, context: str) -> int:
    """Read a non-boolean integer field from a JSON mapping or fail closed."""
    value = mapping.get(field)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} is missing integer field {field}")
    return value


def require_object(mapping: dict[str, object], field: str, context: str) -> dict[str, object]:
    """Read a nested JSON object field or fail closed."""
    value = mapping.get(field)
    if not isinstance(value, dict):
        raise ValueError(f"{context} is missing object field {field}")
    return value
