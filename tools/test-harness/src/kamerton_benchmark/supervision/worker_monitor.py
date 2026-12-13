"""Isolated per-worker adoption: cleanup never scans the embedding controller's children."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable

from ..jsonio import BenchmarkError
from ..machine.exclusive_gpu import held_exclusive_gpu_descriptors
from ..storage.queue_authority import clear_armed_authority_lock
from .process_supervision import enable_subreaper, terminate_descendants

_ARGUMENT_COUNT = 6
_CLEANUP_SECONDS = 15
_MAXIMUM_RESPONSE_BYTES = 1 << 20
_CLEANUP_FAILURE_EXIT = 2


def stop_supervisor(process: subprocess.Popen[bytes]) -> None:
    """Ask the lock-holding adopter to stop/reap its own tree; never kill it prematurely."""
    if process.poll() is None:
        process.send_signal(signal.SIGUSR1)
        try:
            process.wait(timeout=_CLEANUP_SECONDS)
        except subprocess.TimeoutExpired as caught:
            raise BenchmarkError(
                "BENCH_DESCENDANT_CLEANUP", "supervisor cleanup did not reach terminal"
            ) from caught
    if process.returncode == _CLEANUP_FAILURE_EXIT:
        raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", "supervisor reported cleanup failure")


def read_response(
    process: subprocess.Popen[bytes],
    timeout_seconds: float | None,
    cancelled: Callable[[], bool],
) -> bytes:
    """Bound a stalled worker/counter exchange outside the engine's measurement clock."""
    if process.stdout is None:
        raise BenchmarkError("BENCH_WORKER_IO", "worker response pipe is absent")
    deadline = None if timeout_seconds is None else time.monotonic() + timeout_seconds
    cancellation_deadline: float | None = None
    response = bytearray()
    with selectors.DefaultSelector() as selector:
        selector.register(process.stdout, selectors.EVENT_READ)
        while True:
            cancellation = cancelled()
            now = time.monotonic()
            if cancellation and cancellation_deadline is None:
                # Let ordinary engine cancellation publish its joined immutable response first.
                cancellation_deadline = now + _CLEANUP_SECONDS
            if (deadline is not None and now >= deadline) or (
                cancellation_deadline is not None and now >= cancellation_deadline
            ):
                stop_supervisor(process)
                code = "BENCH_CANCELLED" if cancellation else "BENCH_WORKER_TIMEOUT"
                raise BenchmarkError(
                    code, "worker/diagnostic exchange stopped without engine verdict"
                )
            if selector.select(timeout=0.02):
                chunk = os.read(process.stdout.fileno(), 65_536)
                response.extend(chunk)
                if not chunk or b"\n" in chunk or len(response) > _MAXIMUM_RESPONSE_BYTES:
                    return bytes(response)


def supervise(
    executable_fd: int, expected_sha256: str, bundle_fd: int, authority: tuple[int, ...]
) -> int:
    """Share existing pipes directly; add no framing, engine arguments, or clock work."""
    enable_subreaper()
    controller = os.getppid()
    if controller == 1:
        return 2
    stopping = False

    def request_stop(_signal: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGUSR1, request_stop)
    gpu_fds = held_exclusive_gpu_descriptors()
    passed_fds = tuple(dict.fromkeys((executable_fd, bundle_fd, *authority, *gpu_fds)))
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "kamerton_benchmark.supervision.worker",
            "--serve",
            str(executable_fd),
            expected_sha256,
            str(bundle_fd),
            ",".join(str(fd) for fd in authority),
        ],
        stdin=sys.stdin.buffer,
        stdout=sys.stdout.buffer,
        stderr=sys.stderr.buffer,
        pass_fds=passed_fds,
        start_new_session=True,
    )
    try:
        while process.poll() is None:
            if stopping or os.getppid() != controller:
                _stop_worker(process)
                break
            time.sleep(0.02)
    finally:
        if process.poll() is None:
            _stop_worker(process)
        cleanup = terminate_descendants(process, set(), terminate=False)
    if cleanup != "linux_subreaper_procfs_no_survivor_observed" and not (
        (stopping or process.returncode != 0)
        and cleanup == "linux_subreaper_procfs_survivors_terminated"
    ):
        print(f"BENCH_DESCENDANT_CLEANUP: monitor cleanup {cleanup}", file=sys.stderr)
        return 2
    if os.getppid() != controller:
        for fd in authority:
            clear_armed_authority_lock(fd)
    return process.returncode if process.returncode is not None and process.returncode >= 0 else 1


def _stop_worker(process: subprocess.Popen[bytes]) -> None:
    process.terminate()
    try:
        process.wait(timeout=1)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


if __name__ == "__main__":
    if len(sys.argv) != _ARGUMENT_COUNT or sys.argv[1] != "--serve":
        raise SystemExit(2)
    raise SystemExit(
        supervise(
            int(sys.argv[2]),
            sys.argv[3],
            int(sys.argv[4]),
            tuple(int(fd) for fd in sys.argv[5].split(",") if fd),
        )
    )
