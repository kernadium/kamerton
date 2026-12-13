"""Recognized POSIX launcher execution from sealed verified bytes, never a reopened path."""

from __future__ import annotations

import fcntl
import os
import stat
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
_SEALS = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL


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
    writable = os.memfd_create("kamerton-verified-launcher", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        remaining = memoryview(payload)
        while remaining:
            remaining = remaining[os.write(writable, remaining) :]
        fcntl.fcntl(writable, fcntl.F_ADD_SEALS, _SEALS)
        if os.pread(writable, len(payload) + 1, 0) != payload:
            raise BenchmarkError("BENCH_ENGINE_LAUNCH", "sealed launcher bytes differ")
        return os.open(f"/proc/self/fd/{writable}", os.O_RDONLY | os.O_CLOEXEC)
    finally:
        os.close(writable)
