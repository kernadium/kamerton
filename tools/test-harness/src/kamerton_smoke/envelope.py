"""Strict parsing for the non-contract smoke invocation envelope."""

from __future__ import annotations

import codecs
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import NoReturn, cast

type JsonScalar = bool | int | float | str | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]

RULE_ENVELOPE_JSON = "SMOKE_ENVELOPE_JSON"
RULE_ENVELOPE_FIELDS = "SMOKE_ENVELOPE_FIELDS"
RULE_PUBLISHABLE_FALSE = "SMOKE_PUBLISHABLE_FALSE"
RULE_ARGV_LITERAL = "SMOKE_ARGV_LITERAL"
RULE_WORKING_DIRECTORY = "SMOKE_WORKING_DIRECTORY"
RULE_TIMEOUT_BOUND = "SMOKE_TIMEOUT_BOUND"
RULE_OUTPUT_BOUND = "SMOKE_OUTPUT_BOUND"
RULE_FILE_RECORDS = "SMOKE_FILE_RECORDS"
RULE_FILE_PATH = "SMOKE_FILE_PATH"
RULE_FILE_BYTE_COUNT = "SMOKE_FILE_BYTE_COUNT"
RULE_FILE_SHA256 = "SMOKE_FILE_SHA256"

ENVELOPE_RULE_IDS = frozenset(
    {
        RULE_ENVELOPE_JSON,
        RULE_ENVELOPE_FIELDS,
        RULE_PUBLISHABLE_FALSE,
        RULE_ARGV_LITERAL,
        RULE_WORKING_DIRECTORY,
        RULE_TIMEOUT_BOUND,
        RULE_OUTPUT_BOUND,
        RULE_FILE_RECORDS,
        RULE_FILE_PATH,
        RULE_FILE_BYTE_COUNT,
        RULE_FILE_SHA256,
    }
)

_ENVELOPE_FIELDS = frozenset(
    {
        "publishable",
        "argv",
        "working_directory",
        "timeout_milliseconds",
        "maximum_output_bytes",
        "files",
    }
)
_FILE_FIELDS = frozenset({"path", "byte_count", "sha256"})
_SHA256_HEX_LENGTH = 64
ENGINE_DOCUMENTATION_FIELDS: tuple[str, ...] = (
    "status",
    "roadmap",
    "limitations",
    "build",
    "reproduction",
    "hardware",
    "help",
)


class SmokeError(Exception):
    """One stable, mutation-addressable smoke failure."""

    def __init__(self, rule_id: str, message: str) -> None:
        super().__init__(message)
        self.rule_id = rule_id


# Public alias for smoke failure errors.
SmokeFailure = SmokeError


class EngineRegistryError(ValueError):
    """Invalid shared engine-admission metadata, independent of quality execution."""


def load_engine_ids(path: Path, *, repository_root: Path | None = None) -> tuple[str, ...]:
    """Read engine identifiers from complete, validated status-bearing registry rows."""
    return tuple(
        cast(str, row["engine_id"])
        for row in load_engine_rows(path, repository_root=repository_root)
    )


def load_engine_rows(path: Path, *, repository_root: Path | None = None) -> tuple[JsonObject, ...]:
    """Read the same validated registry once for ID and documentation projections."""
    try:
        document = parse_json_object(path.read_bytes(), "engine registry")
    except (OSError, SmokeError) as error:
        message = str(error).replace("duplicate JSON field:", "duplicate JSON key:")
        raise EngineRegistryError(f"cannot read engine registry: {message}") from error
    if set(document) != {"engines"} or not isinstance(document["engines"], list):
        raise EngineRegistryError("engine registry fields differ or engines must be an array")
    root = path.parent.parent if repository_root is None else repository_root
    rows: list[JsonObject] = []
    identifiers: list[str] = []
    for row in document["engines"]:
        if not isinstance(row, dict):
            raise EngineRegistryError("engine must be an object")
        _require_engine_metadata(row, root)
        identifier = row.get("engine_id")
        if not isinstance(identifier, str) or not identifier or "\0" in identifier:
            raise EngineRegistryError("engine_id must be a nonempty NUL-free string")
        identifiers.append(identifier)
        rows.append(row)
    if len(identifiers) != len(set(identifiers)) or identifiers != sorted(identifiers):
        raise EngineRegistryError("engine registry identifiers must be unique and sorted")
    return tuple(rows)


def _require_engine_metadata(row: JsonObject, root: Path) -> None:
    if set(row) != {"engine_id", "status", "documentation"} or row["status"] not in (
        "preview",
        "accepted",
    ):
        raise EngineRegistryError("engine fields differ or status must be preview or accepted")
    documents = row["documentation"]
    if not isinstance(documents, dict) or set(documents) != set(ENGINE_DOCUMENTATION_FIELDS):
        raise EngineRegistryError("engine documentation fields differ")
    for reference in documents.values():
        if not isinstance(reference, str) or not reference or "\0" in reference:
            raise EngineRegistryError("engine documentation must be a nonempty NUL-free string")
        relative = Path(reference)
        target = root / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or target.is_symlink()
            or not target.resolve().is_relative_to(root.resolve())
            or not target.is_file()
        ):
            raise EngineRegistryError("engine documentation must name a contained regular file")


@dataclass(frozen=True, slots=True)
class ExpectedFile:
    """Exact expected regular-file identity relative to the run directory."""

    path: str
    byte_count: int
    sha256: str


@dataclass(frozen=True, slots=True)
class SmokeEnvelope:
    """Validated non-versioned bootstrap invocation values."""

    argv: tuple[str, ...]
    working_directory: str
    timeout_milliseconds: int
    maximum_output_bytes: int
    files: tuple[ExpectedFile, ...]


@dataclass(frozen=True, slots=True)
class LoadedEnvelope:
    """A validated envelope bound to its exact source bytes."""

    envelope: SmokeEnvelope
    serialized: bytes
    byte_count: int
    sha256: str


def parse_json_object(serialized: bytes, description: str) -> JsonObject:
    """Parse strict UTF-8 JSON, rejecting duplicate keys and non-finite tokens."""

    if serialized.startswith(codecs.BOM_UTF8):
        raise SmokeFailure(RULE_ENVELOPE_JSON, f"{description} has a forbidden UTF-8 BOM")
    try:
        decoded = serialized.decode("utf-8", errors="strict")
        parsed = cast(
            JsonValue,
            json.loads(
                decoded,
                object_pairs_hook=object_without_duplicate_keys,
                parse_constant=reject_non_finite_json_token,
                parse_float=parse_finite_json_float,
            ),
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as caught_error:
        raise SmokeFailure(
            RULE_ENVELOPE_JSON,
            f"invalid strict JSON in {description}: {caught_error}",
        ) from caught_error
    if not isinstance(parsed, dict):
        raise SmokeFailure(RULE_ENVELOPE_FIELDS, f"{description} must be one JSON object")
    return parsed


def parse_envelope_bytes(serialized: bytes) -> SmokeEnvelope:
    """Hand-validate the complete six-field smoke envelope."""

    document = parse_json_object(serialized, "smoke envelope")
    _require_exact_fields(document, _ENVELOPE_FIELDS, RULE_ENVELOPE_FIELDS, "envelope")
    if document["publishable"] is not False:
        raise SmokeFailure(RULE_PUBLISHABLE_FALSE, "publishable must be the Boolean false")
    argv = _parse_argv(document["argv"])
    working_directory = _parse_relative_path(
        document["working_directory"],
        RULE_WORKING_DIRECTORY,
        allow_dot=True,
    )
    timeout_milliseconds = _bounded_integer(
        document["timeout_milliseconds"],
        1,
        60_000,
        RULE_TIMEOUT_BOUND,
        "timeout_milliseconds",
    )
    maximum_output_bytes = _bounded_integer(
        document["maximum_output_bytes"],
        1,
        1_048_576,
        RULE_OUTPUT_BOUND,
        "maximum_output_bytes",
    )
    files = _parse_expected_files(document["files"])
    return SmokeEnvelope(
        argv,
        working_directory,
        timeout_milliseconds,
        maximum_output_bytes,
        files,
    )


def load_envelope(path: Path) -> LoadedEnvelope:
    """Read and validate one envelope while retaining its byte identity."""

    try:
        serialized = path.read_bytes()
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_ENVELOPE_JSON, f"cannot read smoke envelope: {path}"
        ) from caught_error
    envelope = parse_envelope_bytes(serialized)
    return LoadedEnvelope(
        envelope,
        serialized,
        len(serialized),
        hashlib.sha256(serialized).hexdigest(),
    )


def resolve_working_directory(repository_root: Path, relative_path: str) -> Path:
    """Resolve an existing directory without allowing symlink or containment escape."""

    try:
        root = repository_root.resolve(strict=True)
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_WORKING_DIRECTORY,
            f"repository root is unavailable: {repository_root}",
        ) from caught_error
    candidate = root if relative_path == "." else root.joinpath(*relative_path.split("/"))
    current = root
    try:
        for component in () if relative_path == "." else relative_path.split("/"):
            current = current / component
            if current.is_symlink():
                raise SmokeFailure(
                    RULE_WORKING_DIRECTORY,
                    f"working directory traverses a symlink: {relative_path}",
                )
        resolved = candidate.resolve(strict=True)
        resolved.relative_to(root)
    except SmokeFailure:
        raise
    except (OSError, ValueError) as caught_error:
        raise SmokeFailure(
            RULE_WORKING_DIRECTORY,
            f"working directory is unavailable or escapes the repository: {relative_path}",
        ) from caught_error
    if not resolved.is_dir():
        raise SmokeFailure(
            RULE_WORKING_DIRECTORY, f"working directory is not a directory: {relative_path}"
        )
    return resolved


def _parse_argv(value: JsonValue) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise SmokeFailure(RULE_ARGV_LITERAL, "argv must be a nonempty array")
    arguments: list[str] = []
    for argument in value:
        if not isinstance(argument, str) or not argument or "\0" in argument:
            raise SmokeFailure(
                RULE_ARGV_LITERAL,
                "argv entries must be nonempty NUL-free strings",
            )
        arguments.append(argument)
    return tuple(arguments)


def _parse_expected_files(value: JsonValue) -> tuple[ExpectedFile, ...]:
    if not isinstance(value, list) or not value:
        raise SmokeFailure(RULE_FILE_RECORDS, "files must be a nonempty array")
    records: list[ExpectedFile] = []
    for item in value:
        if not isinstance(item, dict):
            raise SmokeFailure(RULE_FILE_RECORDS, "every file record must be an object")
        _require_exact_fields(item, _FILE_FIELDS, RULE_FILE_RECORDS, "file record")
        path = _parse_relative_path(item["path"], RULE_FILE_PATH, allow_dot=False)
        byte_count = _bounded_integer(
            item["byte_count"],
            0,
            9_223_372_036_854_775_807,
            RULE_FILE_BYTE_COUNT,
            "file byte_count",
        )
        sha256 = item["sha256"]
        if not isinstance(sha256, str) or not _is_lower_sha256(sha256):
            raise SmokeFailure(
                RULE_FILE_SHA256,
                "file sha256 must be 64 lowercase hexadecimal characters",
            )
        records.append(ExpectedFile(path, byte_count, sha256))
    paths = tuple(record.path for record in records)
    if paths != tuple(sorted(paths)) or len(paths) != len(set(paths)):
        raise SmokeFailure(RULE_FILE_RECORDS, "file paths must be sorted and unique")
    return tuple(records)


def _parse_relative_path(value: JsonValue, rule_id: str, *, allow_dot: bool) -> str:
    if not isinstance(value, str):
        raise SmokeFailure(rule_id, "path must be a nonempty NUL-free POSIX relative path")
    if not value or "\0" in value or "\\" in value:
        raise SmokeFailure(rule_id, "path must be a nonempty NUL-free POSIX relative path")
    if not _is_normalized_relative_path(value, allow_dot=allow_dot):
        raise SmokeFailure(rule_id, f"path is not normalized and contained: {value}")
    return value


def _is_normalized_relative_path(value: str, *, allow_dot: bool) -> bool:
    if value == ".":
        return allow_dot
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or str(parsed) != value:
        return False
    return all(component not in {"", ".", ".."} for component in parsed.parts)


def _bounded_integer(
    value: JsonValue,
    minimum: int,
    maximum: int,
    rule_id: str,
    field_name: str,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise SmokeFailure(
            rule_id,
            f"{field_name} must be an integer from {minimum} through {maximum}",
        )
    return value


def _require_exact_fields(
    document: JsonObject,
    expected: frozenset[str],
    rule_id: str,
    description: str,
) -> None:
    actual = frozenset(document)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise SmokeFailure(
            rule_id,
            f"{description} fields differ; missing={missing}, unknown={unknown}",
        )


class DuplicateJsonKeyError(ValueError):
    """Strict JSON decoding encountered a repeated key in one object."""


def object_without_duplicate_keys[ValueT](pairs: list[tuple[str, ValueT]]) -> dict[str, ValueT]:
    """Reject duplicate JSON object keys while preserving value typing."""

    result: dict[str, ValueT] = {}
    for name, value in pairs:
        if name in result:
            raise DuplicateJsonKeyError(f"duplicate JSON field: {name}")
        result[name] = value
    return result


def reject_non_finite_json_token(token: str) -> NoReturn:
    """Reject JSON NaN and Infinity constants."""

    raise ValueError(f"non-finite JSON token is forbidden: {token}")


def parse_finite_json_float(token: str) -> float:
    """Parse one JSON float while forbidding overflow to infinity."""

    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number is forbidden: {token}")
    return value


def _is_lower_sha256(value: str) -> bool:
    return len(value) == _SHA256_HEX_LENGTH and all(
        character in "0123456789abcdef" for character in value
    )


__all__ = [
    "ENGINE_DOCUMENTATION_FIELDS",
    "ENVELOPE_RULE_IDS",
    "DuplicateJsonKeyError",
    "EngineRegistryError",
    "ExpectedFile",
    "JsonObject",
    "JsonValue",
    "LoadedEnvelope",
    "SmokeEnvelope",
    "SmokeError",
    "SmokeFailure",
    "load_engine_ids",
    "load_engine_rows",
    "load_envelope",
    "object_without_duplicate_keys",
    "parse_envelope_bytes",
    "parse_finite_json_float",
    "parse_json_object",
    "reject_non_finite_json_token",
    "resolve_working_directory",
]
