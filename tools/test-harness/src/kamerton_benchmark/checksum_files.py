"""Shared nofollow create-once and verified-read helpers for checksum-named binary files."""

from __future__ import annotations

import ctypes
import errno
import os
import secrets
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from .jsonio import BenchmarkError, read_regular_descriptor, sha256_bytes

_DIRECTORY_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_READ_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
_TEMP_WRITE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW
_RENAME_NOREPLACE = 1
_LIBC = ctypes.CDLL(None, use_errno=True)
_RENAMEAT2 = _LIBC.renameat2
_RENAMEAT2.argtypes = (
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_uint,
)
_RENAMEAT2.restype = ctypes.c_int


@dataclass(frozen=True, slots=True)
class ChecksumFileSpec:
    """Bounds and error-taxonomy metadata for one checksum-named file class."""

    maximum_bytes: int
    error_code: str
    description: str


def open_nofollow_directory(directory: Path, error_code: str, message: str) -> int:
    """Open an existing directory without following symlinks."""
    try:
        return os.open(directory, _DIRECTORY_FLAGS)
    except OSError as error:
        raise BenchmarkError(error_code, message) from error


def read_regular_at(dir_fd: int, name: str, spec: ChecksumFileSpec) -> bytes:
    """Read one bounded single-link regular file relative to an open directory descriptor."""
    try:
        descriptor = os.open(name, _FILE_READ_FLAGS, dir_fd=dir_fd)
    except OSError as error:
        raise BenchmarkError(spec.error_code, f"{spec.description} file is unreadable") from error
    try:
        return read_regular_descriptor(descriptor, maximum_bytes=spec.maximum_bytes)
    except BenchmarkError as error:
        if error.code == "BENCH_JSON_SIZE":
            raise BenchmarkError(
                spec.error_code, f"{spec.description} exceeds byte budget"
            ) from error
        raise BenchmarkError(
            spec.error_code, f"{spec.description} must be a single-link regular file"
        ) from error
    finally:
        os.close(descriptor)


def verify_checksum_file_at(
    dir_fd: int,
    name: str,
    expected_byte_count: int,
    expected_sha256: str,
    spec: ChecksumFileSpec,
) -> bytes:
    """Read one checksum-named file and verify its exact byte count and SHA-256 digest."""
    payload = read_regular_at(dir_fd, name, spec)
    if len(payload) != expected_byte_count:
        raise BenchmarkError(spec.error_code, f"{spec.description} size differs")
    if sha256_bytes(payload) != expected_sha256:
        raise BenchmarkError(spec.error_code, f"{spec.description} digest differs")
    return payload


def _rename_noreplace_at(dir_fd: int, source_name: str, target_name: str) -> bool:
    """Atomically install source_name at target_name with single link and no overwrite."""
    ctypes.set_errno(0)
    result = int(
        _RENAMEAT2(
            dir_fd,
            os.fsencode(source_name),
            dir_fd,
            os.fsencode(target_name),
            _RENAME_NOREPLACE,
        )
    )
    if result == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        return False
    raise OSError(err, os.strerror(err), target_name)


def _stage_and_publish_once_at(dir_fd: int, name: str, serialized: bytes) -> bool:
    """Stage full bytes privately, fsync, and install atomically with RENAME_NOREPLACE."""
    temp_name = f".{name}.{os.getpid()}.{secrets.token_hex(6)}.tmp"
    created_temp = False
    try:
        descriptor = os.open(temp_name, _TEMP_WRITE_FLAGS, 0o600, dir_fd=dir_fd)
        created_temp = True
        try:
            view = memoryview(serialized)
            while view:
                view = view[os.write(descriptor, view) :]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        if not _rename_noreplace_at(dir_fd, temp_name, name):
            return False
        created_temp = False
        os.fsync(dir_fd)
        return True
    finally:
        if created_temp:
            with suppress(FileNotFoundError):
                os.unlink(temp_name, dir_fd=dir_fd)


def publish_file_once_at(
    dir_fd: int,
    name: str,
    serialized: bytes,
    *,
    create_error_code: str = "BENCH_FILE_CREATE",
    description: str = "file",
) -> None:
    """Atomically publish complete bytes create-once without ever replacing an existing file."""
    try:
        published = _stage_and_publish_once_at(dir_fd, name, serialized)
    except OSError as error:
        raise BenchmarkError(create_error_code, f"cannot create {description} {name}") from error
    if not published:
        raise BenchmarkError(create_error_code, f"cannot create {description} {name}")


def write_checksum_file_at(
    dir_fd: int,
    name: str,
    serialized: bytes,
    spec: ChecksumFileSpec,
    *,
    create_error_code: str,
) -> None:
    """Publish bytes create-once via temp file, fsync, RENAME_NOREPLACE, and directory fsync."""
    try:
        published = _stage_and_publish_once_at(dir_fd, name, serialized)
    except OSError as error:
        raise BenchmarkError(
            create_error_code, f"cannot create {spec.description} file {name}"
        ) from error
    if not published:
        existing = read_regular_at(
            dir_fd,
            name,
            ChecksumFileSpec(spec.maximum_bytes, spec.error_code, f"retained {spec.description}"),
        )
        if existing != serialized:
            raise BenchmarkError(
                spec.error_code, f"existing checksum {spec.description} file differs"
            )


__all__ = [
    "ChecksumFileSpec",
    "open_nofollow_directory",
    "publish_file_once_at",
    "read_regular_at",
    "verify_checksum_file_at",
    "write_checksum_file_at",
]
