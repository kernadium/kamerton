"""Safe regular-file loading, deterministic formatting, canonical hashing, and schema validation."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import rfc8785
from jsonschema import Draft202012Validator
from kamerton_build.strict_json import StrictJsonError, loads_unique_json
from referencing import Registry, Resource

from .errors import HardwareConfigError, HardwareConfigFinding

MAXIMUM_JSON_BYTES = 1_048_576
SCHEMA_NAMES = (
    "hardware-data-types.schema.json",
    "hardware-catalog.schema.json",
    "hardware-device.schema.json",
)


def safe_regular_bytes(path: Path) -> bytes:
    """Read one regular non-symlink file with link count 1 and bounded byte size."""

    try:
        metadata = path.lstat()
    except OSError as error:
        raise HardwareConfigError("HW_FILE_MISSING", f"cannot stat {path}: {error}") from error
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or path.is_symlink():
        raise HardwareConfigError("HW_FILE_TYPE", f"must be a regular non-symlink file: {path}")
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise HardwareConfigError("HW_FILE_TYPE", f"file type changed on open: {path}")
            raw = stream.read(MAXIMUM_JSON_BYTES + 1)
    except OSError as error:
        raise HardwareConfigError("HW_FILE_READ", f"cannot read {path}: {error}") from error
    if len(raw) > MAXIMUM_JSON_BYTES:
        raise HardwareConfigError("HW_FILE_TOO_LARGE", f"{path} exceeds {MAXIMUM_JSON_BYTES} bytes")
    return raw


def format_pretty_json(document: Mapping[str, object]) -> str:
    """Deterministic on-disk formatting for hardware configuration files."""

    return json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def canonical_sha256(document: Mapping[str, object]) -> str:
    """RFC 8785 canonical JSON SHA-256 digest computed in memory."""

    return hashlib.sha256(rfc8785.dumps(cast(Any, document))).hexdigest()


def _find_float_pointer(node: object, pointer: str) -> str | None:
    if type(node) is float:
        return pointer or "<root>"
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = f"{pointer}/{key}" if pointer else str(key)
            found = _find_float_pointer(value, child)
            if found is not None:
                return found
    elif isinstance(node, list):
        for index, item in enumerate(node):
            found = _find_float_pointer(item, f"{pointer}[{index}]")
            if found is not None:
                return found
    return None


def load_strict_object(
    path: Path, relative_path: str
) -> tuple[dict[str, object], list[HardwareConfigFinding]]:
    """Load UTF-8 strict JSON object (no BOM, duplicates, floats, or non-finite values)."""

    raw = safe_regular_bytes(path)
    if raw.startswith(b"\xef\xbb\xbf"):
        raise HardwareConfigError("HW_JSON_BOM", f"{relative_path} starts with a UTF-8 BOM")
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise HardwareConfigError("HW_UTF8_INVALID", f"{relative_path}: {error}") from error
    try:
        parsed = loads_unique_json(text)
    except StrictJsonError as error:
        raise HardwareConfigError("HW_STRICT_JSON", f"{relative_path}: {error}") from error
    if not isinstance(parsed, dict):
        raise HardwareConfigError("HW_NOT_OBJECT", f"{relative_path} root must be a JSON object")
    float_pointer = _find_float_pointer(parsed, "")
    if float_pointer is not None:
        raise HardwareConfigError(
            "HW_FLOAT_FORBIDDEN",
            f"{relative_path}: floating-point number forbidden at {float_pointer}",
        )
    document = cast(dict[str, object], parsed)
    findings: list[HardwareConfigFinding] = []
    if text != format_pretty_json(document):
        findings.append(
            HardwareConfigFinding(
                "error",
                "HW_JSON_FORMAT",
                relative_path,
                "file is not formatted with indent=2, sort_keys=True, ensure_ascii=False, and LF",
            )
        )
    return document, findings


def build_schema_validators(schema_root: Path) -> dict[str, Draft202012Validator]:
    """Load Draft 2020-12 hardware schemas into an offline referencing.Registry."""

    registry: Registry[object] = Registry()
    schemas: dict[str, dict[str, object]] = {}
    for filename in SCHEMA_NAMES:
        path = schema_root / filename
        raw = safe_regular_bytes(path)
        parsed = loads_unique_json(raw.decode("utf-8", errors="strict"))
        if not isinstance(parsed, dict):
            raise HardwareConfigError("HW_SCHEMA_INVALID", f"{filename} must be a JSON object")
        schema = cast(dict[str, object], parsed)
        Draft202012Validator.check_schema(schema)
        schemas[filename] = schema
        resource: Resource[object] = Resource.from_contents(schema)
        registry = registry.with_resource(filename, resource)
        schema_id = schema.get("$id")
        if isinstance(schema_id, str):
            registry = registry.with_resource(schema_id, resource)
    return {
        filename: Draft202012Validator(schema, registry=registry)
        for filename, schema in schemas.items()
    }


def schema_findings(
    validator: Draft202012Validator, document: Mapping[str, object], relative_path: str
) -> list[HardwareConfigFinding]:
    """Return sorted schema validation errors as structured findings."""

    errors = sorted(validator.iter_errors(document), key=lambda err: (list(err.path), err.message))
    findings: list[HardwareConfigFinding] = []
    for err in errors:
        location = "/".join(str(part) for part in err.path) or "<root>"
        findings.append(
            HardwareConfigFinding(
                "error",
                "HW_SCHEMA_ERROR",
                relative_path,
                f"{location}: {err.message}",
            )
        )
    return findings


__all__ = [
    "MAXIMUM_JSON_BYTES",
    "SCHEMA_NAMES",
    "build_schema_validators",
    "canonical_sha256",
    "format_pretty_json",
    "load_strict_object",
    "safe_regular_bytes",
    "schema_findings",
]
