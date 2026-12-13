"""Create-once checksum-named diagnostic streams and digest-only byte identities."""

from __future__ import annotations

import os
from pathlib import Path

from .checksum_files import (
    ChecksumFileSpec,
    open_nofollow_directory,
    verify_checksum_file_at,
    write_checksum_file_at,
)
from .jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_integer,
    require_object,
    require_sha256,
    require_string,
    sha256_bytes,
)

MAXIMUM_STREAM_BYTES = 1 << 20
_STREAM_FIELDS = frozenset({"path", "byte_count", "sha256"})
_DIGEST_FIELDS = frozenset({"byte_count", "sha256"})
_WRITE_SPEC = ChecksumFileSpec(MAXIMUM_STREAM_BYTES, "BENCH_STREAM_IDENTITY", "stream")


def _stream_filename(digest: str) -> str:
    return f"stream-{digest}.bin"


def write_stream_record(directory_fd: int, serialized: bytes) -> JsonObject:
    """Persist bytes once under a checksum-named file and return its JSON reference."""
    if len(serialized) > MAXIMUM_STREAM_BYTES:
        raise BenchmarkError("BENCH_ENGINE_OUTPUT", "engine diagnostic stream exceeds bound")
    digest = sha256_bytes(serialized)
    name = _stream_filename(digest)
    write_checksum_file_at(
        directory_fd,
        name,
        serialized,
        _WRITE_SPEC,
        create_error_code="BENCH_FILE_CREATE",
    )
    return {
        "path": name,
        "byte_count": len(serialized),
        "sha256": digest,
    }


def verify_stream_record(directory: Path, value: JsonValue, description: str) -> bytes:
    """Verify one checksum-named stream file reference and return its verified bytes."""
    record = require_object(value, description)
    require_exact_fields(record, _STREAM_FIELDS, description)
    byte_count = require_integer(
        record["byte_count"], 0, MAXIMUM_STREAM_BYTES, f"{description} bytes"
    )
    digest = require_sha256(
        record["sha256"], f"{description} sha256", error_code="BENCH_STREAM_IDENTITY"
    )
    path = require_string(record["path"], f"{description} path")
    if path != _stream_filename(digest):
        raise BenchmarkError("BENCH_STREAM_IDENTITY", f"{description} path differs")
    dir_fd = open_nofollow_directory(
        directory, "BENCH_STREAM_IDENTITY", f"{description} directory is unreadable"
    )
    try:
        return verify_checksum_file_at(
            dir_fd,
            path,
            byte_count,
            digest,
            ChecksumFileSpec(MAXIMUM_STREAM_BYTES, "BENCH_STREAM_IDENTITY", description),
        )
    finally:
        os.close(dir_fd)


def digest_record(serialized: bytes) -> JsonObject:
    """Return a byte-count and SHA-256 identity without embedding binary bytes in JSON."""
    if len(serialized) > MAXIMUM_STREAM_BYTES:
        raise BenchmarkError("BENCH_STREAM_IDENTITY", "byte identity payload exceeds stream bound")
    return {
        "byte_count": len(serialized),
        "sha256": sha256_bytes(serialized),
    }


def verify_digest_record(value: JsonValue, description: str) -> None:
    """Verify a byte-count and SHA-256 identity record without inline bytes."""
    record = require_object(value, description)
    require_exact_fields(record, _DIGEST_FIELDS, description)
    require_integer(record["byte_count"], 0, MAXIMUM_STREAM_BYTES, f"{description} bytes")
    require_sha256(record["sha256"], f"{description} sha256", error_code="BENCH_STREAM_IDENTITY")


__all__ = [
    "MAXIMUM_STREAM_BYTES",
    "digest_record",
    "verify_digest_record",
    "verify_stream_record",
    "write_stream_record",
]
