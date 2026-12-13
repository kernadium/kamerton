"""Strict canonical JSON and bounded local-file primitives for benchmark evidence."""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import re
import stat
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any, cast

import jsonschema
import rfc8785
from kamerton_smoke.envelope import (
    object_without_duplicate_keys,
    parse_finite_json_float,
    reject_non_finite_json_token,
)
from referencing import Registry, Resource
from referencing.exceptions import CannotDetermineSpecification, Unresolvable

from . import json_structure

MAXIMUM_JSON_ARRAY_ITEMS = json_structure.MAXIMUM_JSON_ARRAY_ITEMS
MAXIMUM_JSON_BYTES = json_structure.MAXIMUM_JSON_BYTES
MAXIMUM_JSON_DEPTH = json_structure.MAXIMUM_JSON_DEPTH
MAXIMUM_JSON_NODES = json_structure.MAXIMUM_JSON_NODES
MAXIMUM_JSON_STRING_CHARACTERS = json_structure.MAXIMUM_JSON_STRING_CHARACTERS

type JsonScalar = bool | int | float | str | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]

_AGGREGATE_DOCUMENT_KINDS = frozenset(
    {"raw", "report", "checkpoint", "comparison_run", "command_envelope"}
)

_PUBLIC_VALIDATORS: dict[str, jsonschema.Draft202012Validator] = {}
_PUBLIC_SCHEMA_DEPENDENCIES = {
    "command-envelope.schema.json": (
        "cell-artifact-manifest.schema.json",
        "publication-assessment.schema.json",
    ),
    "training-report.schema.json": ("command-envelope.schema.json",),
}
_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW


class BenchmarkError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        exit_status: int | None = None,
        has_valid_failed_report: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.exit_status = exit_status
        self.has_valid_failed_report = has_valid_failed_report


def _preflight(decoded: str, description: str, document_kind: str) -> None:
    maximum_nodes, maximum_array = (
        (
            json_structure.MAXIMUM_AGGREGATE_JSON_NODES,
            json_structure.MAXIMUM_AGGREGATE_JSON_ARRAY_ITEMS,
        )
        if document_kind in _AGGREGATE_DOCUMENT_KINDS
        else (MAXIMUM_JSON_NODES, MAXIMUM_JSON_ARRAY_ITEMS)
    )
    try:
        json_structure.preflight_json_structure(
            decoded,
            description,
            maximum_nodes=maximum_nodes,
            maximum_array_items=maximum_array,
            maximum_string_characters=MAXIMUM_JSON_STRING_CHARACTERS,
        )
    except json_structure.JsonStructureError as error:
        raise BenchmarkError("BENCH_JSON_STRUCTURE", str(error)) from error


def open_authenticated_directory(path: Path, *, create: bool = True) -> int:
    """Open (or, with create, also make) an absolute directory through authenticated dirfds."""

    if not path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts[1:]):
        raise BenchmarkError("BENCH_STATE_ROOT", "state root must be a canonical absolute path")
    descriptor = os.open("/", _DIRECTORY_FLAGS)
    try:
        replacement = open_directory_at(descriptor, path.parts[1:], create=create)
    finally:
        os.close(descriptor)
    return replacement


def open_directory_at(parent: int, parts: tuple[str, ...], *, create: bool) -> int:
    """Traverse relative directory components without following symlinks."""

    current = os.dup(parent)
    try:
        for part in parts:
            if create:
                with suppress(FileExistsError):
                    os.mkdir(part, 0o700, dir_fd=current)
            replacement = os.open(part, _DIRECTORY_FLAGS, dir_fd=current)
            os.close(current)
            current = replacement
        metadata = os.fstat(current)
        if not stat.S_ISDIR(metadata.st_mode):
            raise OSError("state component is not a directory")
        return current
    except OSError as caught_error:
        os.close(current)
        raise BenchmarkError("BENCH_STATE_ROOT", "authentication failed") from caught_error


def open_parent_at(root_fd: int, parts: tuple[str, ...], *, create: bool) -> tuple[int, str]:
    """Open the authenticated parent of a relative state path."""

    if not parts:
        raise BenchmarkError("BENCH_PATH", "state file path is empty")
    return open_directory_at(root_fd, parts[:-1], create=create), parts[-1]


def write_new_at(parent: int, leaf: str, serialized: bytes) -> None:
    """Durably create one regular file relative to an authenticated dirfd."""

    try:
        descriptor = os.open(
            leaf,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
        with os.fdopen(descriptor, "wb", closefd=True) as output_file:
            output_file.write(serialized)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.fsync(parent)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_FILE_CREATE", f"cannot create state file {leaf}"
        ) from caught_error


def exists_at(parent: int, leaf: str) -> bool:
    """Test for a non-followed child relative to an authenticated dirfd."""

    try:
        descriptor = os.open(leaf, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW, dir_fd=parent)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    os.close(descriptor)
    return True


def validate_relative_path(value: str, description: str) -> str:
    """Validate one canonical non-traversing POSIX relative path."""

    path = PurePosixPath(value)
    if (
        not value
        or value != path.as_posix()
        or path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise BenchmarkError("BENCH_PATH", f"{description} is not a canonical relative path")
    return value


def validate_artifact_path(
    value: JsonValue,
    description: str,
    maximum_parts: int,
    maximum_characters: int,
) -> str:
    """Validate a canonical artifact path with explicit structural bounds."""

    text = require_string(value, description)
    path = PurePosixPath(text)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != text:
        raise BenchmarkError("BENCH_ARTIFACT_PATH", f"{description} is not canonical relative")
    if len(path.parts) > maximum_parts or len(text) > maximum_characters:
        raise BenchmarkError("BENCH_ARTIFACT_PATH", f"{description} exceeds bound")
    return text


def parse_json_bytes(serialized: bytes, description: str, *, document_kind: str = "") -> JsonObject:
    if len(serialized) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError(
            "BENCH_JSON_SIZE",
            f"{description} exceeds the JSON byte budget ({MAXIMUM_JSON_BYTES} bytes)",
        )
    if serialized.startswith(codecs.BOM_UTF8):
        raise BenchmarkError("BENCH_JSON_ENCODING", f"{description} has a UTF-8 BOM")
    try:
        decoded = serialized.decode("utf-8", errors="strict")
        _preflight(decoded, description, document_kind)
        value = cast(
            JsonValue,
            json.loads(
                decoded,
                object_pairs_hook=object_without_duplicate_keys,
                parse_constant=reject_non_finite_json_token,
                parse_float=parse_finite_json_float,
            ),
        )
    except RecursionError as caught_error:
        raise BenchmarkError(
            "BENCH_JSON_STRUCTURE", f"{description} exceeds the JSON recursion budget"
        ) from caught_error
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as caught_error:
        raise BenchmarkError(
            "BENCH_JSON_INVALID", f"invalid {description}: {caught_error}"
        ) from caught_error
    if not isinstance(value, dict):
        raise BenchmarkError("BENCH_JSON_OBJECT", f"{description} must be one JSON object")
    return value


def load_json(
    path: Path, description: str, *, canonical: bool = False, document_kind: str = ""
) -> JsonObject:
    serialized = read_regular_file(path)
    document = parse_json_bytes(serialized, description, document_kind=document_kind)
    if canonical and canonical_json_bytes(document) != serialized:
        raise BenchmarkError("BENCH_JSON_CANONICAL", f"{description} is not canonical JSON")
    return document


def canonical_json_bytes(value: JsonValue) -> bytes:
    """Canonicalize identity/hash inputs; document admission is deliberately separate."""
    try:
        return rfc8785.dumps(cast(Any, value))
    except RecursionError as caught_error:
        raise BenchmarkError(
            "BENCH_JSON_STRUCTURE", "value exceeds the JSON recursion budget"
        ) from caught_error
    except (rfc8785.CanonicalizationError, ValueError, TypeError) as caught_error:
        raise BenchmarkError(
            "BENCH_JSON_CANONICAL", f"value cannot be canonicalized: {caught_error}"
        ) from caught_error


def document_json_bytes(
    value: JsonValue,
    *,
    document_kind: str = "",
    description: str = "published JSON",
    newline: bool = False,
) -> bytes:
    """Admit every document before publication, using the same bounds as its reader."""
    try:
        serialized = canonical_json_bytes(value)
    except BenchmarkError as error:
        raise BenchmarkError(error.code, f"{description}: {error}") from error
    serialized += b"\n" if newline else b""
    if len(serialized) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError(
            "BENCH_JSON_SIZE",
            f"{description} exceeds the JSON byte budget ({MAXIMUM_JSON_BYTES} bytes)",
        )
    _preflight(serialized.decode("utf-8"), description, document_kind)
    return serialized


def sha256_bytes(serialized: bytes) -> str:
    return hashlib.sha256(serialized).hexdigest()


def require_sha256(value: JsonValue, label: str, *, error_code: str) -> str:
    """The one lowercase digest grammar for plan and runtime identity fields."""
    text = require_string(value, label)
    if _LOWER_SHA256.fullmatch(text) is None:
        raise BenchmarkError(error_code, f"invalid digest for {label}")
    return text


def sha256_file(path: Path) -> str:
    return sha256_bytes(read_regular_file(path))


def resolve_json_pointer(root: JsonValue, pointer: str) -> JsonValue:
    """Resolve one non-root JSON pointer or fail with the benchmark error taxonomy."""

    if not pointer.startswith("/"):
        raise BenchmarkError("BENCH_JSON_POINTER", "evidence pointer is not absolute")
    current = root
    try:
        for encoded in pointer[1:].split("/"):
            segment = encoded.replace("~1", "/").replace("~0", "~")
            if isinstance(current, list):
                current = current[int(segment)]
            elif isinstance(current, dict):
                current = current[segment]
            else:
                raise LookupError
    except (LookupError, ValueError) as caught_error:
        raise BenchmarkError(
            "BENCH_JSON_POINTER", "evidence pointer does not resolve"
        ) from caught_error
    return current


def verify_executable_descriptor(descriptor: int, expected_sha256: str) -> bool:
    try:
        metadata = os.fstat(descriptor)
        if not metadata.st_mode & 0o111:
            return False
        _byte_count, digest = descriptor_identity(descriptor)
        return digest == expected_sha256
    except BenchmarkError, OSError:
        return False


def descriptor_identity(
    descriptor: int, *, error_code: str = "BENCH_FILE_IDENTITY"
) -> tuple[int, str]:
    """Hash one singly-linked regular file through its already-open descriptor."""

    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
        raise BenchmarkError(error_code, "descriptor is not singly linked")
    return regular_descriptor_identity(descriptor, error_code=error_code)


def regular_descriptor_identity(
    descriptor: int, *, error_code: str = "BENCH_FILE_IDENTITY"
) -> tuple[int, str]:
    """Authenticate an opened registered copy source, not an execution descriptor."""
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        raise BenchmarkError(error_code, "copy source is not a regular file")
    digest = hashlib.sha256()
    total = 0
    os.lseek(descriptor, 0, os.SEEK_SET)
    while chunk := os.read(descriptor, 1 << 20):
        digest.update(chunk)
        total += len(chunk)
    os.lseek(descriptor, 0, os.SEEK_SET)
    return total, digest.hexdigest()


def read_regular_file(path: Path, *, maximum_bytes: int | None = None) -> bytes:
    """Read a regular file within the JSON budget, or a caller's shape-derived TensorPack bound."""
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(path, flags)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_FILE_READ", f"cannot read regular file {path}"
        ) from caught_error
    try:
        return read_regular_descriptor(
            descriptor, maximum_bytes=maximum_bytes, description=path.name
        )
    finally:
        os.close(descriptor)


def read_regular_descriptor(
    descriptor: int,
    *,
    maximum_bytes: int | None = None,
    description: str | None = None,
) -> bytes:
    """Read the already-open inode with the same regular-file and byte limits."""
    # The JSON budget is resolved per call; only an explicit TensorPack bound replaces it.
    limit = MAXIMUM_JSON_BYTES if maximum_bytes is None else maximum_bytes
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1:
            raise OSError("descriptor is not a singly-linked regular file")
        with os.fdopen(os.dup(descriptor), "rb") as input_file:
            serialized = input_file.read(limit + 1)
    except OSError as caught_error:
        raise BenchmarkError("BENCH_FILE_READ", "cannot read regular descriptor") from caught_error
    if len(serialized) > limit:
        detail = (
            f" ({description}, budget {limit} bytes)" if description else f" (budget {limit} bytes)"
        )
        raise BenchmarkError("BENCH_JSON_SIZE", f"file exceeds byte budget{detail}")
    return serialized


def require_exact_fields(
    document: JsonObject,
    expected: frozenset[str],
    description: str,
) -> None:
    actual = frozenset(document)
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise BenchmarkError(
            "BENCH_SCHEMA_FIELDS",
            f"{description} fields differ; missing={missing}, unknown={unknown}",
        )


def require_string(value: JsonValue, description: str) -> str:
    if not isinstance(value, str) or not value:
        raise BenchmarkError("BENCH_SCHEMA_TYPE", f"{description} must be a nonempty string")
    return value


def require_integer(value: JsonValue, minimum: int, maximum: int, description: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise BenchmarkError(
            "BENCH_SCHEMA_TYPE",
            f"{description} must be an integer in [{minimum}, {maximum}]",
        )
    return value


def require_object(value: JsonValue, description: str) -> JsonObject:
    if not isinstance(value, dict):
        raise BenchmarkError("BENCH_SCHEMA_TYPE", f"{description} must be an object")
    return value


def require_array(value: JsonValue, description: str) -> list[JsonValue]:
    if not isinstance(value, list):
        raise BenchmarkError("BENCH_SCHEMA_TYPE", f"{description} must be an array")
    return value


def public_schema_dependencies(schema_filename: str) -> tuple[str, ...]:
    """Return the registered schema files a document validator needs in addition to its root."""
    return _PUBLIC_SCHEMA_DEPENDENCIES.get(schema_filename, ())


def validate_public_document(
    repository_root: Path,
    schema_filename: str,
    document: JsonObject,
) -> None:
    filenames = (schema_filename, *public_schema_dependencies(schema_filename))
    sources = {
        name: read_regular_file(repository_root / "benchmarks/schemas" / name) for name in filenames
    }
    schema_identity = sha256_bytes(
        canonical_json_bytes({name: sha256_bytes(payload) for name, payload in sources.items()})
    )
    try:
        validator = _PUBLIC_VALIDATORS.get(schema_identity)
        if validator is None:
            schema = parse_json_bytes(sources[schema_filename], f"public schema {schema_filename}")
            jsonschema.Draft202012Validator.check_schema(schema)
            registry = Registry()
            for name in filenames[1:]:
                dependency = parse_json_bytes(sources[name], f"public schema {name}")
                jsonschema.Draft202012Validator.check_schema(dependency)
                identity = require_string(dependency.get("$id"), "public schema identity")
                registry = registry.with_resource(identity, Resource.from_contents(dependency))
            validator = jsonschema.Draft202012Validator(schema, registry=registry)
            _PUBLIC_VALIDATORS[schema_identity] = validator
        validator.validate(document)
    except (jsonschema.SchemaError, jsonschema.ValidationError) as caught_error:
        location = "/".join(str(part) for part in caught_error.absolute_path)
        detail = f" at /{location}" if location else ""
        raise BenchmarkError(
            "BENCH_PUBLIC_SCHEMA",
            f"{schema_filename} validation failed{detail}: {caught_error.message[:1024]}",
        ) from caught_error
    except (CannotDetermineSpecification, Unresolvable) as caught_error:
        raise BenchmarkError(
            "BENCH_PUBLIC_SCHEMA",
            f"{schema_filename} reference resolution failed: {str(caught_error)[:1024]}",
        ) from caught_error
    except BenchmarkError as caught_error:
        raise BenchmarkError(
            "BENCH_PUBLIC_SCHEMA",
            f"{schema_filename} schema loading failed: {str(caught_error)[:1024]}",
        ) from caught_error
