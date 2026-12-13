"""Duplicate-key-rejecting JSON loader shared by build and quality tools."""

from __future__ import annotations

import json
from pathlib import Path


class StrictJsonError(ValueError):
    """Raised when strict UTF-8 JSON cannot be retrieved or decoded."""


class DuplicateJsonKeyError(StrictJsonError):
    """Raised when an object repeats a key."""


class NonFiniteJsonError(StrictJsonError):
    """Raised when JSON contains a non-finite constant such as NaN or Infinity."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJsonKeyError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> object:
    raise NonFiniteJsonError(f"non-finite JSON constant: {value}")


def loads_unique_json(serialized: str) -> object:
    """Load JSON while rejecting duplicate keys at every nesting level."""

    try:
        return json.loads(
            serialized,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
        )
    except json.JSONDecodeError as error:
        raise StrictJsonError(f"invalid JSON: {error}") from error


def load_unique_json(path: Path) -> object:
    """Read UTF-8 JSON from a path and reject duplicate keys."""

    try:
        serialized = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise StrictJsonError(f"cannot read UTF-8 JSON {path}: {error}") from error
    return loads_unique_json(serialized)


__all__ = [
    "DuplicateJsonKeyError",
    "NonFiniteJsonError",
    "StrictJsonError",
    "load_unique_json",
    "loads_unique_json",
]
