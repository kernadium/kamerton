"""Recognized POSIX launcher execution from sealed verified bytes, never a reopened path."""

from __future__ import annotations

import ctypes
import fcntl
import os
import platform
import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    descriptor_identity,
    sha256_bytes,
)

SHELL_HEADER = b"#!/bin/sh\n"


def _compute_seal_mask() -> int | None:
    try:
        return int(fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL)
    except AttributeError:
        if sys.platform != "linux":
            return None
        return (
            int(getattr(fcntl, "F_SEAL_WRITE", 8))
            | int(getattr(fcntl, "F_SEAL_GROW", 4))
            | int(getattr(fcntl, "F_SEAL_SHRINK", 2))
            | int(getattr(fcntl, "F_SEAL_SEAL", 1))
        )


_SEALS: int | None = _compute_seal_mask()


def _create_sealable_memfd_linux(name: str) -> int:
    """Create a sealable Linux memfd only when Python omits os.memfd_create or MFD_* flags."""
    if sys.platform != "linux":
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "memfd_create is unavailable")
    flags = int(getattr(os, "MFD_CLOEXEC", 1)) | int(getattr(os, "MFD_ALLOW_SEALING", 2))
    create = getattr(os, "memfd_create", None)
    if create is not None:
        return int(create(name, flags))
    if platform.machine() != "x86_64":
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "memfd_create is unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.argtypes = [ctypes.c_long, ctypes.c_char_p, ctypes.c_uint]
    libc.syscall.restype = ctypes.c_long
    descriptor = int(libc.syscall(319, name.encode("utf-8"), flags))
    if descriptor < 0:
        error_code = ctypes.get_errno()
        raise OSError(error_code, os.strerror(error_code))
    return descriptor


def _add_seals_linux(descriptor: int) -> None:
    """Apply Linux memfd seals only when Python omits fcntl.F_ADD_SEALS or F_SEAL_*."""
    if sys.platform != "linux":
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "fcntl seal attributes are unavailable")
    seals = (
        int(getattr(fcntl, "F_SEAL_WRITE", 8))
        | int(getattr(fcntl, "F_SEAL_GROW", 4))
        | int(getattr(fcntl, "F_SEAL_SHRINK", 2))
        | int(getattr(fcntl, "F_SEAL_SEAL", 1))
    )
    fcntl.fcntl(descriptor, int(getattr(fcntl, "F_ADD_SEALS", 1033)), seals)


class ShellLaunch(NamedTuple):
    snapshot: int
    interpreter: int


@contextmanager
def authenticated_shell_launch(
    executable_fd: int,
    expected_sha256: str | None,
    shell: JsonObject | None,
) -> Iterator[ShellLaunch | None]:
    """Keep native/other shebang behavior; a POSIX launch requires a bound interpreter."""
    if shell is None:
        yield None
        return
    if os.pread(executable_fd, len(SHELL_HEADER), 0) != SHELL_HEADER:
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "bound shell differs from executable form")
    if expected_sha256 is None:
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "POSIX launcher requires authenticated shell")
    snapshot = _sealed_snapshot(executable_fd, expected_sha256)
    interpreter = -1
    try:
        path = Path("/bin/sh").resolve(strict=True)
        interpreter = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        byte_count, digest = descriptor_identity(interpreter)
        if (str(path), byte_count, digest) != (shell["path"], shell["byte_count"], shell["sha256"]):
            raise BenchmarkError("BENCH_ENGINE_LAUNCH", "bound shell interpreter changed")
        if not os.fstat(interpreter).st_mode & 0o111:
            raise BenchmarkError("BENCH_ENGINE_LAUNCH", "shell interpreter is not executable")
        yield ShellLaunch(snapshot, interpreter)
    finally:
        if interpreter >= 0:
            os.close(interpreter)
        os.close(snapshot)


def _sealed_snapshot(descriptor: int, expected_sha256: str) -> int:
    metadata = os.fstat(descriptor)
    if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 or not metadata.st_mode & 0o111:
        raise BenchmarkError(
            "BENCH_ENGINE_LAUNCH", "launcher is not a singly-linked executable file"
        )
    if os.fstatvfs(descriptor).f_flag & os.ST_NOEXEC:
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "launcher filesystem forbids execution")
    payload = os.pread(descriptor, MAXIMUM_JSON_BYTES + 1, 0)
    if len(payload) > MAXIMUM_JSON_BYTES or sha256_bytes(payload) != expected_sha256:
        raise BenchmarkError(
            "BENCH_ENGINE_LAUNCH", "exact launcher snapshot differs from bound bytes"
        )
    try:
        writable = os.memfd_create(
            "kamerton-verified-launcher", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
        )
    except AttributeError:
        writable = _create_sealable_memfd_linux("kamerton-verified-launcher")
    try:
        remaining = memoryview(payload)
        while remaining:
            remaining = remaining[os.write(writable, remaining) :]
        if _SEALS is None:
            _add_seals_linux(writable)
        else:
            try:
                fcntl.fcntl(writable, fcntl.F_ADD_SEALS, _SEALS)
            except AttributeError:
                _add_seals_linux(writable)
        if os.pread(writable, len(payload) + 1, 0) != payload:
            raise BenchmarkError("BENCH_ENGINE_LAUNCH", "sealed launcher bytes differ")
        return os.open(f"/proc/self/fd/{writable}", os.O_RDONLY | os.O_CLOEXEC)
    finally:
        os.close(writable)
