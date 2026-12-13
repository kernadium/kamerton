"""Strict JSON loading and the common protected-decision JSON schema."""

from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import rfc8785
from jsonschema import Draft202012Validator, ValidationError
from kamerton_build.strict_json import (
    DuplicateJsonKeyError,
    NonFiniteJsonError,
    StrictJsonError,
    loads_unique_json,
)

from .decision_contract_errors import DecisionContractError
from .decision_contract_spec import DECISION_IDS

_NONEMPTY_STRING = {"type": "string", "minLength": 1}
_STRING_ARRAY = {"type": "array", "items": _NONEMPTY_STRING, "uniqueItems": True}
_OBJECT_ARRAY = {"type": "array", "items": {"type": "object"}, "minItems": 1}
_NONEMPTY_OBJECT = {"type": "object", "minProperties": 1}
# Evidence cites published repository files by path; the bound check proves each file exists.
_PUBLISHED_EVIDENCE = {
    "type": "object",
    "properties": {
        "class": {"enum": ["Read", "Measured", "Derived"]},
        "contribution": _NONEMPTY_STRING,
        "path": {
            "type": "string",
            "pattern": "^(benchmarks|canonical-reference|spec|src|tests|tools)/[A-Za-z0-9_.@+/-]+$",
        },
    },
    "required": ["class", "contribution", "path"],
    "additionalProperties": False,
}
_COMMON_PROPERTIES = {
    "alternatives": {**_OBJECT_ARRAY, "minItems": 2},
    "compatibility": _NONEMPTY_OBJECT,
    "cross_language_implications": {"anyOf": [_NONEMPTY_OBJECT, {"type": "array", "minItems": 1}]},
    "decision_id": _NONEMPTY_STRING,
    "dependencies": {
        "type": "object",
        "properties": {"dependent_surfaces": {**_STRING_ARRAY, "minItems": 1}},
        "required": ["dependent_surfaces"],
        "additionalProperties": False,
    },
    "golden_impact": _NONEMPTY_OBJECT,
    "invariants": {"type": "array", "minItems": 1},
    "negative_cases": {"type": "array"},
    "non_goals": {**_STRING_ARRAY, "minItems": 1},
    "normative_value": _NONEMPTY_OBJECT,
    "question": _NONEMPTY_STRING,
    "revision": {"type": "integer", "minimum": 1},
    "schema": {"const": "kamerton.protected-decision/v1"},
    "source_evidence": {"type": "array", "items": _PUBLISHED_EVIDENCE, "minItems": 1},
    "title": _NONEMPTY_STRING,
}
_OPTIONAL_COMMON_PROPERTIES = frozenset({"dependencies"})
_REQUIRED_COMMON_PROPERTIES = [
    name for name in _COMMON_PROPERTIES if name not in _OPTIONAL_COMMON_PROPERTIES
]
_COMMON_VALIDATOR = Draft202012Validator(
    {
        "type": "object",
        "properties": _COMMON_PROPERTIES,
        "required": _REQUIRED_COMMON_PROPERTIES,
        "additionalProperties": False,
    }
)


@dataclass(frozen=True, slots=True)
class FileIdentity:
    byte_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class DecisionSetResult:
    candidate_count: int
    candidate_total_bytes: int


def _safe_regular_bytes(path: Path) -> bytes:
    try:
        metadata = path.lstat()
    except OSError as error:
        raise DecisionContractError("DECISION_FILE_MISSING", str(path)) from error
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or path.is_symlink():
        raise DecisionContractError("DECISION_FILE_TYPE", str(path))
    try:
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_nlink != 1:
                raise DecisionContractError("DECISION_FILE_TYPE", str(path))
            return stream.read()
    except OSError as error:
        raise DecisionContractError("DECISION_FILE_READ", str(path)) from error


def load_canonical_object(path: Path) -> tuple[Mapping[str, object], FileIdentity]:
    """Load one regular strict-JSON file and prove its bytes are RFC 8785 canonical."""

    serialized = _safe_regular_bytes(path)
    if serialized.startswith(b"\xef\xbb\xbf"):
        raise DecisionContractError("DECISION_JSON_BOM", str(path))
    try:
        text = serialized.decode("utf-8", errors="strict")
        parsed = loads_unique_json(text)
    except UnicodeError as error:
        raise DecisionContractError("DECISION_JSON_UTF8", str(path)) from error
    except DuplicateJsonKeyError as error:
        raise DecisionContractError("DECISION_DUPLICATE_JSON_KEY", str(error)) from error
    except NonFiniteJsonError as error:
        raise DecisionContractError("DECISION_NONFINITE_JSON", str(error)) from error
    except StrictJsonError as error:
        raise DecisionContractError("DECISION_JSON_SYNTAX", str(path)) from error
    if not isinstance(parsed, dict) or not all(isinstance(key, str) for key in parsed):
        raise DecisionContractError("DECISION_JSON_OBJECT", str(path))
    if rfc8785.dumps(parsed) != serialized:
        raise DecisionContractError("DECISION_RFC8785", str(path))
    return cast(Mapping[str, object], parsed), FileIdentity(
        len(serialized), hashlib.sha256(serialized).hexdigest()
    )


def validate_common_schema(document: Mapping[str, object], decision_id: str) -> None:
    """Validate structure, not a second copy of the protected document's meaning."""

    try:
        _COMMON_VALIDATOR.validate(document)
    except ValidationError as error:
        location = ".".join(str(item) for item in error.absolute_path) or "<root>"
        raise DecisionContractError(
            "DECISION_COMMON_SCHEMA", f"{decision_id} {location}: {error.message}"
        ) from error
    if document["decision_id"] != decision_id:
        raise DecisionContractError("DECISION_COMMON_SCHEMA", f"{decision_id} identity")


def validate_decision(path: Path) -> tuple[str, FileIdentity]:
    document, identity = load_canonical_object(path)
    decision_id = path.stem
    if decision_id not in DECISION_IDS:
        raise DecisionContractError("DECISION_SET", decision_id)
    validate_common_schema(document, decision_id)
    return decision_id, identity


def require_evidence_files(
    repository_root: Path, document: Mapping[str, object], decision_id: str
) -> None:
    """Require every cited evidence path to name a regular file in this repository."""

    root = repository_root.resolve(strict=True)
    for item in cast(list[Mapping[str, object]], document["source_evidence"]):
        cited = cast(str, item["path"])
        parts = cited.split("/")
        if not parts or any(part in {"", ".", ".."} for part in parts):
            raise DecisionContractError("DECISION_EVIDENCE_FILE", f"{decision_id} {cited}")
        current = root
        for part in parts:
            current = current / part
            if current.is_symlink():
                raise DecisionContractError("DECISION_EVIDENCE_FILE", f"{decision_id} {cited}")
        try:
            resolved = current.resolve(strict=True)
            resolved.relative_to(root)
        except (OSError, ValueError) as error:
            raise DecisionContractError(
                "DECISION_EVIDENCE_FILE", f"{decision_id} {cited}"
            ) from error
        if not resolved.is_file():
            raise DecisionContractError("DECISION_EVIDENCE_FILE", f"{decision_id} {cited}")


def validate_bound_repository(repository_root: Path) -> DecisionSetResult:
    """Validate the common schema without copying protected decision values."""

    identities: dict[str, FileIdentity] = {}
    for decision_id in DECISION_IDS:
        path = repository_root / f"spec/decisions/{decision_id}.json"
        identities[decision_id] = validate_decision(path)[1]
        require_evidence_files(repository_root, load_canonical_object(path)[0], decision_id)
    return DecisionSetResult(
        len(identities),
        sum(identity.byte_count for identity in identities.values()),
    )


__all__ = [
    "DecisionContractError",
    "DecisionSetResult",
    "FileIdentity",
    "load_canonical_object",
    "require_evidence_files",
    "validate_bound_repository",
    "validate_common_schema",
    "validate_decision",
]
