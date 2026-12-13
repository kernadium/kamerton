"""Nofollow discovery and digest verification for capability evidence sidecar payloads."""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..checksum_files import ChecksumFileSpec, open_nofollow_directory, verify_checksum_file_at
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    require_sha256,
    require_string,
)

PAYLOAD_DIRECTORY = "payloads"
_DECIMAL_RE = re.compile(r"^(?:0|[1-9][0-9]*)\Z", flags=re.ASCII)
_MAXIMUM_DECIMAL_DIGITS = len(str(MAXIMUM_JSON_BYTES))
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_PAYLOAD_SPEC = ChecksumFileSpec(
    MAXIMUM_JSON_BYTES, "BENCH_CAPABILITY_PAYLOAD", "capability payload"
)
# Known capability-evidence locations that hold detached payload references.
_PAYLOAD_SLOTS: tuple[tuple[str, ...], ...] = (
    ("prepared_build_roster",),
    ("observations", "dtype_observations", "*", "emitted_files", "*"),
    ("library_observations", "*", "executed_program", "emitted_files", "*"),
)


def _parse_byte_count(value: JsonValue) -> int:
    if not isinstance(value, str) or _DECIMAL_RE.fullmatch(value) is None:
        raise BenchmarkError(
            "BENCH_CAPABILITY_PAYLOAD",
            "capability payload byte_count must be a canonical unsigned decimal string",
        )
    if len(value) > _MAXIMUM_DECIMAL_DIGITS or int(value) > MAXIMUM_JSON_BYTES:
        raise BenchmarkError("BENCH_CAPABILITY_PAYLOAD", "capability payload exceeds byte budget")
    return int(value)


def _record_reference(value: JsonValue, expected: dict[str, int], visited: set[int]) -> None:
    node = require_object(value, "capability payload reference")
    visited.add(id(node))
    path = require_string(node.get("path"), "capability payload path")
    digest = require_sha256(
        node.get("sha256"), "capability payload sha256", error_code="BENCH_CAPABILITY_PAYLOAD"
    )
    if path != f"{PAYLOAD_DIRECTORY}/{digest}":
        raise BenchmarkError(
            "BENCH_CAPABILITY_PAYLOAD", "capability payload path differs from sha256"
        )
    size = _parse_byte_count(node.get("byte_count"))
    previous = expected.get(digest)
    if previous is not None and previous != size:
        raise BenchmarkError(
            "BENCH_CAPABILITY_PAYLOAD", "conflicting capability payload references"
        )
    expected[digest] = size


def _walk_slot(
    value: JsonValue, segments: tuple[str, ...], expected: dict[str, int], visited: set[int]
) -> None:
    if not segments:
        _record_reference(value, expected, visited)
        return
    head, tail = segments[0], segments[1:]
    if head == "*":
        for item in require_array(value, "capability payload list"):
            _walk_slot(item, tail, expected, visited)
        return
    mapping = require_object(value, f"capability {head} container")
    if head in mapping:
        _walk_slot(mapping[head], tail, expected, visited)


def _refuse_undeclared_payload_paths(value: JsonValue, visited: set[int]) -> None:
    if isinstance(value, list):
        for item in value:
            _refuse_undeclared_payload_paths(item, visited)
        return
    if not isinstance(value, dict):
        return
    path = value.get("path")
    if (
        id(value) not in visited
        and isinstance(path, str)
        and (path == PAYLOAD_DIRECTORY or path.startswith(PAYLOAD_DIRECTORY + "/"))
    ):
        raise BenchmarkError("BENCH_CAPABILITY_PAYLOAD", "undeclared capability payload reference")
    for child in value.values():
        _refuse_undeclared_payload_paths(child, visited)


def _open_payloads_directory(outputs_directory: Path) -> int | None:
    outputs_fd = open_nofollow_directory(
        outputs_directory,
        "BENCH_CAPABILITY_PAYLOAD",
        "capability outputs directory is unreadable",
    )
    try:
        try:
            return os.open(PAYLOAD_DIRECTORY, _DIRECTORY_FLAGS, dir_fd=outputs_fd)
        except FileNotFoundError:
            return None
        except OSError as error:
            raise BenchmarkError(
                "BENCH_CAPABILITY_PAYLOAD", "capability payload directory is unreadable"
            ) from error
    finally:
        os.close(outputs_fd)


def _list_directory_names(dir_fd: int) -> list[str]:
    try:
        with os.scandir(dir_fd) as entries:
            return sorted(entry.name for entry in entries)
    except OSError as error:
        raise BenchmarkError(
            "BENCH_CAPABILITY_PAYLOAD", "capability payload directory listing failed"
        ) from error


def capability_payload_paths(outputs_directory: Path) -> list[Path]:
    """Return sorted sidecar paths under outputs/payloads without following symlinks."""
    payloads_fd = _open_payloads_directory(outputs_directory)
    if payloads_fd is None:
        return []
    try:
        names = _list_directory_names(payloads_fd)
    finally:
        os.close(payloads_fd)
    return [outputs_directory / PAYLOAD_DIRECTORY / name for name in names]


def verify_capability_payloads(evidence_path: Path, evidence: JsonObject) -> None:
    """Verify every known payload sidecar and refuse undeclared, missing, or extra files."""
    expected: dict[str, int] = {}
    visited: set[int] = set()
    for slot in _PAYLOAD_SLOTS:
        _walk_slot(evidence, slot, expected, visited)
    _refuse_undeclared_payload_paths(evidence, visited)
    payloads_fd = _open_payloads_directory(evidence_path.parent)
    if payloads_fd is None:
        if expected:
            raise BenchmarkError(
                "BENCH_CAPABILITY_PAYLOAD", "capability payload directory is missing"
            )
        return
    try:
        actual_names = set(_list_directory_names(payloads_fd))
        missing = sorted(set(expected) - actual_names)
        if missing:
            raise BenchmarkError(
                "BENCH_CAPABILITY_PAYLOAD", f"missing capability payload file: {missing[0]}"
            )
        extra = sorted(actual_names - set(expected))
        if extra:
            raise BenchmarkError(
                "BENCH_CAPABILITY_PAYLOAD", f"unreferenced capability payload file: {extra[0]}"
            )
        for digest in sorted(expected):
            verify_checksum_file_at(payloads_fd, digest, expected[digest], digest, _PAYLOAD_SPEC)
    finally:
        os.close(payloads_fd)


__all__ = [
    "PAYLOAD_DIRECTORY",
    "capability_payload_paths",
    "verify_capability_payloads",
]
