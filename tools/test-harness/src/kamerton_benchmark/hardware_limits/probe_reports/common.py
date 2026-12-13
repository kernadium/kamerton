"""Shared low-level evidence guards for standalone CPU and ROCm roof probe reports."""

from __future__ import annotations

import math
from pathlib import Path
from typing import cast

from ..errors import ConfigurationError
from ..schemas import JsonObject, JsonValue
from ..semantic_types import MAXIMUM_UNSIGNED_64


def resolve_repository_root(repository_root: str | Path | None, label: str) -> Path:
    """Resolve and verify an explicit standalone roof-verification repository root."""

    if repository_root is None:
        raise ConfigurationError(
            "standalone roof verification requires an explicit repository root"
        )
    root = Path(repository_root).resolve()
    if not root.is_dir():
        raise ConfigurationError(f"{label} repository root must be an existing directory")
    return root


def require_probe_binding(document: JsonObject, expected_sha256: str, label: str) -> None:
    """Verify that a probe section binds the authenticated execution-identity digest."""

    if document["execution_binding_sha256"] != expected_sha256:
        raise ConfigurationError(f"{label} does not bind authenticated execution identity")


def checked_product(*factors: int, label: str) -> int:
    """Multiply positive exact factors while rejecting nonpositive inputs and uint64 overflow."""

    product = math.prod(factors)
    if any(factor <= 0 for factor in factors) or product > MAXIMUM_UNSIGNED_64:
        raise ConfigurationError(f"{label} exact work count is invalid or overflows uint64")
    return product


def unsigned_64(value: str, label: str, *, positive: bool = False) -> int:
    """Parse one decimal string inside the [0, 2^64-1] or [1, 2^64-1] evidence range."""

    parsed = int(value)
    minimum = 1 if positive else 0
    if not minimum <= parsed <= MAXIMUM_UNSIGNED_64:
        if positive:
            raise ConfigurationError(f"{label} is outside positive unsigned 64-bit range")
        raise ConfigurationError(f"{label} is outside the unsigned 64-bit evidence range")
    return parsed


def positive_uint64_field(
    document: JsonObject,
    field_name: str,
    *,
    label_prefix: str = "",
) -> int:
    """Parse one positive decimal uint64 field from a validated JSON object."""

    label = f"{label_prefix} {field_name}" if label_prefix else field_name
    return unsigned_64(cast(str, document[field_name]), label, positive=True)


def unsigned_64_field(
    document: JsonObject,
    field_name: str,
    *,
    label_prefix: str = "",
) -> int:
    """Parse one nonnegative decimal uint64 field from a validated JSON object."""

    label = f"{label_prefix} {field_name}" if label_prefix else field_name
    return unsigned_64(cast(str, document[field_name]), label, positive=False)


def positive_native_int(document: JsonObject, field_name: str) -> int:
    """Read one schema-validated integer field and enforce positivity."""

    value = cast(int, document[field_name])
    if value <= 0:
        raise ConfigurationError(f"{field_name} must be positive")
    return value


def identity_text(document: JsonObject, field_name: str, label: str) -> str:
    """Read one identity text field while forbidding embedded NUL bytes."""

    value = cast(str, document[field_name])
    if "\0" in value:
        raise ConfigurationError(f"{label} identity field contains NUL: {field_name}")
    return value


def object_field(document: JsonObject, field_name: str) -> JsonObject:
    """Narrow one schema-validated object field from a JSON object."""

    return cast(JsonObject, document[field_name])


def as_json_object(value: JsonValue) -> JsonObject:
    """Narrow one schema-validated JSON value to a JSON object."""

    return cast(JsonObject, value)


__all__ = [
    "as_json_object",
    "checked_product",
    "identity_text",
    "object_field",
    "positive_native_int",
    "positive_uint64_field",
    "require_probe_binding",
    "resolve_repository_root",
    "unsigned_64",
    "unsigned_64_field",
]
