"""Minimal Linux exec guard: no harness models, validators, or artifact readers."""

from __future__ import annotations

import ctypes
import errno
import fcntl
import json
import os
import resource
import signal
import sys
from pathlib import Path
from typing import NamedTuple

_GUARD_ARGUMENT_COUNT = 4
_MAXIMUM_PREFIX_ARGUMENTS = 32  # Bound the worker-authenticated launch prefix.
_MAXIMUM_ARGUMENT_CHARACTERS = 4096
_STANDARD_DESCRIPTOR_COUNT = 3
_SHELL_DESCRIPTOR_COUNT = 2
EXEC_STATUS_FLOOR_BYTES = 8  # Unsigned 64-bit pre-exec maxrss, in KiB.

_LINUX_PR_SET_PDEATHSIG = 1


def validated_launch_prefix(value: object, *, registered_build: bool = False) -> tuple[str, ...]:
    """The guard and controller share only this stdlib-only resource validation.

    Identity comes from authenticated source/build/argv, not a partial option denylist.
    """
    if not isinstance(value, list) or not 1 <= len(value) <= (
        128 if registered_build else _MAXIMUM_PREFIX_ARGUMENTS
    ):
        raise ValueError("bounded launch prefix required")
    if any(
        not isinstance(item, str)
        or not item
        or "\0" in item
        or len(item) > _MAXIMUM_ARGUMENT_CHARACTERS
        for item in value
    ):
        raise ValueError("invalid bound launch argument")
    return tuple(value)


class LaunchDescriptors(NamedTuple):
    shell: list[int] | None = None
    exec_status_fd: int | None = None
    session: bool = False


_DEFAULT_DESCRIPTORS = LaunchDescriptors()


def launch_engine(
    executable_fd: int,
    operation: str,
    executable_name: str,
    prefix: list[str] | None = None,
    descriptors: LaunchDescriptors = _DEFAULT_DESCRIPTORS,
) -> None:
    """Enter the admitted executable inode without importing the measurement core."""
    shell, exec_status_fd, session = descriptors
    if session and operation not in {"train", "forward"}:
        os._exit(127)
    if exec_status_fd is not None:
        os.set_inheritable(exec_status_fd, False)
    if operation not in {"capabilities", "init", "train", "forward", "registered_build"}:
        os._exit(127)
    if prefix is None and executable_name not in {
        "kamerton-engine-dotnet_educational",
        "kamerton-engine-dotnet_optimized",
        "kamerton-engine-rust_optimized",
    }:
        os._exit(127)
    if prefix is not None:
        try:
            validated_launch_prefix(prefix, registered_build=operation == "registered_build")
        except ValueError:
            os._exit(127)
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_LINUX_PR_SET_PDEATHSIG, signal.SIGKILL) != 0 or os.getppid() == 1:
        os._exit(127)
    if shell is not None:
        _launch_sealed_shell(shell, operation, prefix, exec_status_fd, session=session)
    _observed_exec(
        executable_fd,
        [
            *(prefix if prefix is not None else [executable_name]),
            *(
                []
                if operation == "registered_build"
                else _ordinary_arguments(operation, session=session)
            ),
        ],
        status_fd=exec_status_fd,
    )


def _ordinary_arguments(operation: str, *, session: bool) -> list[str]:
    return [
        operation,
        *(["--session"] if session else ["--request", "request.json"]),
        "--report",
        "outputs/report.json",
    ]


def _observed_exec(executable: int, argv: list[str], status_fd: int | None) -> None:
    environment = os.environ.copy()
    if status_fd is not None:
        # exec retains the outgoing address space's high-water, including an
        # inherited vfork parent. This floor must never become engine evidence.
        floor_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        os.write(status_fd, b"R" + floor_kb.to_bytes(EXEC_STATUS_FLOOR_BYTES, "big"))
    try:
        os.execve(executable, argv, environment)
    except OSError:
        if status_fd is not None:
            os.write(status_fd, b"F")
        raise


def _launch_sealed_shell(
    shell: list[int],
    operation: str,
    prefix: list[str] | None,
    exec_status_fd: int | None,
    *,
    session: bool = False,
) -> None:
    if (
        not isinstance(shell, list)
        or len(shell) != _SHELL_DESCRIPTOR_COUNT
        or any(type(value) is not int or value < _STANDARD_DESCRIPTOR_COUNT for value in shell)
        or prefix is None
        or len(prefix) != 1
    ):
        os._exit(127)
    snapshot, interpreter = shell
    try:
        required = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_SEAL
        seals = fcntl.fcntl(snapshot, fcntl.F_GET_SEALS)
    except AttributeError:
        if sys.platform != "linux":
            os._exit(127)
        required = (
            int(getattr(fcntl, "F_SEAL_WRITE", 8))
            | int(getattr(fcntl, "F_SEAL_GROW", 4))
            | int(getattr(fcntl, "F_SEAL_SHRINK", 2))
            | int(getattr(fcntl, "F_SEAL_SEAL", 1))
        )
        seals = fcntl.fcntl(snapshot, int(getattr(fcntl, "F_GET_SEALS", 1034)))
    if (
        seals & required != required
        or fcntl.fcntl(snapshot, fcntl.F_GETFL) & os.O_ACCMODE != os.O_RDONLY
    ):
        os._exit(127)
    # Only the immutable read-only script fd survives the launcher's exec into Julia.
    for entry in Path("/proc/self/fd").iterdir():
        descriptor = int(entry.name)
        if descriptor >= _STANDARD_DESCRIPTOR_COUNT:
            try:
                os.set_inheritable(descriptor, descriptor == snapshot)
            except OSError as error:
                if error.errno != errno.EBADF:
                    os._exit(127)
                # The directory iterator's own already-closed fd is not inherited.
    _observed_exec(
        interpreter,
        [
            "/bin/sh",
            "-c",
            f". /proc/self/fd/{snapshot}",
            prefix[0],
            *_ordinary_arguments(operation, session=session),
        ],
        exec_status_fd,
    )


if __name__ == "__main__":
    exec_status_fd = None
    if sys.argv[1:2] == ["--exec-status-fd"]:
        exec_status_fd = int(sys.argv[2])
        del sys.argv[1:3]
    ordinary_session = sys.argv[1:2] == ["--ordinary-session"]
    if ordinary_session:
        del sys.argv[1]
    if len(sys.argv) not in {
        _GUARD_ARGUMENT_COUNT,
        _GUARD_ARGUMENT_COUNT + 1,
        _GUARD_ARGUMENT_COUNT + 2,
    }:
        raise SystemExit(2)
    launch_engine(
        int(sys.argv[1]),
        sys.argv[2],
        sys.argv[3],
        json.loads(sys.argv[4]) if len(sys.argv) >= _GUARD_ARGUMENT_COUNT + 1 else None,
        LaunchDescriptors(
            json.loads(sys.argv[5]) if len(sys.argv) == _GUARD_ARGUMENT_COUNT + 2 else None,
            exec_status_fd,
            ordinary_session,
        ),
    )
