"""Create-once checksum-named binary storage and replay reads for smoke child streams."""

from __future__ import annotations

import hashlib
import os
import re
import secrets
import stat
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .envelope import SmokeFailure
from .process import ProcessResult

RULE_DIAGNOSTIC_FIELDS = "SMOKE_DIAGNOSTIC_FIELDS"
RULE_OUTPUT_IDENTITY = "SMOKE_OUTPUT_IDENTITY"

_STREAMS_DIRECTORY = "streams"
_SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class RetainedStreamReference:
    """One create-once checksum-named retained-output file beside a diagnostic."""

    relative_path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class RetainedStreams:
    """Create-once retained stdout and stderr stream references for one diagnostic."""

    stdout: RetainedStreamReference
    stderr: RetainedStreamReference


def _read_regular_at(dir_fd: int, filename: str, maximum_bytes: int) -> bytes:
    file_fd = os.open(
        filename,
        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
        dir_fd=dir_fd,
    )
    try:
        if not stat.S_ISREG(os.fstat(file_fd).st_mode):
            raise OSError(f"retained stream is not a regular file: {filename}")
        chunks: list[bytes] = []
        remaining = maximum_bytes + 1
        while remaining > 0:
            chunk = os.read(file_fd, remaining)
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)
    finally:
        os.close(file_fd)


def _publish_stream_once(dir_fd: int, filename: str, payload: bytes, relative_path: str) -> None:
    temp_name = f".{filename}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    try:
        temp_fd = os.open(
            temp_name,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC,
            0o644,
            dir_fd=dir_fd,
        )
        try:
            view = memoryview(payload)
            written = 0
            while written < len(view):
                written += os.write(temp_fd, view[written:])
            os.fsync(temp_fd)
        finally:
            os.close(temp_fd)
        try:
            os.link(temp_name, filename, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except FileExistsError:
            existing = _read_regular_at(dir_fd, filename, len(payload))
            if existing != payload:
                raise SmokeFailure(
                    RULE_DIAGNOSTIC_FIELDS,
                    f"retained stream content differs for {relative_path}",
                ) from None
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_FIELDS,
            f"cannot write retained stream: {relative_path}",
        ) from caught_error
    finally:
        with suppress(FileNotFoundError):
            os.unlink(temp_name, dir_fd=dir_fd)


def _write_retained_stream(diagnostic_parent: Path, payload: bytes) -> RetainedStreamReference:
    """Publish retained stream bytes once under streams/<sha256>.bin."""

    digest = hashlib.sha256(payload).hexdigest()
    filename = f"{digest}.bin"
    relative_path = f"{_STREAMS_DIRECTORY}/{filename}"
    streams_dir = diagnostic_parent / _STREAMS_DIRECTORY
    try:
        streams_dir.mkdir(parents=True, exist_ok=True)
        dir_fd = os.open(streams_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_DIAGNOSTIC_FIELDS,
            f"cannot open retained stream directory: {streams_dir}",
        ) from caught_error
    try:
        _publish_stream_once(dir_fd, filename, payload, relative_path)
    finally:
        os.close(dir_fd)
    return RetainedStreamReference(relative_path, digest)


def write_retained_streams(diagnostic_parent: Path, process: ProcessResult) -> RetainedStreams:
    """Publish retained stdout and stderr streams once beside a diagnostic."""

    return RetainedStreams(
        stdout=_write_retained_stream(diagnostic_parent, process.stdout.retained),
        stderr=_write_retained_stream(diagnostic_parent, process.stderr.retained),
    )


def read_retained_stream(
    diagnostic_parent: Path,
    relative_path: str,
    expected_sha256: str,
    maximum_bytes: int,
) -> bytes:
    """Read a checksum-named retained stream file without following symlinks."""

    if (
        _SHA256_HEX.fullmatch(expected_sha256) is None
        or relative_path != f"{_STREAMS_DIRECTORY}/{expected_sha256}.bin"
    ):
        raise SmokeFailure(
            RULE_OUTPUT_IDENTITY,
            f"retained stream reference is invalid: {relative_path}",
        )
    streams_dir = diagnostic_parent / _STREAMS_DIRECTORY
    try:
        dir_fd = os.open(streams_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_OUTPUT_IDENTITY,
            f"cannot open retained stream directory: {streams_dir}",
        ) from caught_error
    try:
        retained = _read_regular_at(dir_fd, f"{expected_sha256}.bin", maximum_bytes)
    except OSError as caught_error:
        raise SmokeFailure(
            RULE_OUTPUT_IDENTITY,
            f"cannot read retained stream: {relative_path}",
        ) from caught_error
    finally:
        os.close(dir_fd)
    if len(retained) > maximum_bytes:
        raise SmokeFailure(
            RULE_OUTPUT_IDENTITY,
            f"retained stream exceeds bound: {relative_path}",
        )
    if hashlib.sha256(retained).hexdigest() != expected_sha256:
        raise SmokeFailure(
            RULE_OUTPUT_IDENTITY,
            f"retained stream digest differs: {relative_path}",
        )
    return retained


__all__ = [
    "RULE_DIAGNOSTIC_FIELDS",
    "RULE_OUTPUT_IDENTITY",
    "RetainedStreamReference",
    "RetainedStreams",
    "read_retained_stream",
    "write_retained_streams",
]
