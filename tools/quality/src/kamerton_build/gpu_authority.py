"""One kernel-held lock that lets a single command at a time use the GPU.

The lock is an operating-system lock on one shared file that must already exist, taken only
around the commands that need the GPU and released by the kernel when the last process holding it
ends. A command holding it runs under a supervisor (see kamerton_quality.command_supervisor), so
the lock is released only after every process of the command has stopped. The authority is off
unless the switch names the shared file, because a caller that already wraps commands in the same
lock would otherwise wait for itself. The lock file must never be deleted or replaced while jobs
run, and must be on a local file system (on NFS the kernel lock does not separate threads).
"""

from __future__ import annotations

import importlib
import math
import os
import shlex
import stat
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from . import gpu_queue, gpu_slots, process_environment
from .gpu_queue import GpuQueue, JobRecord
from .registry import BuildError

# The switch: the absolute path of the shared lock file. Unset means the authority is off.
SWITCH = "KAMERTON_GPU_AUTHORITY"
# Optional: the absolute path of the log of finished jobs; by default it sits beside the lock file.
LOG_SWITCH = "KAMERTON_GPU_AUTHORITY_LOG"
# Optional: maximum concurrent GPU commands (default 1 = exclusive mode).
MAX_SLOTS_SWITCH = gpu_slots.MAX_SLOTS_SWITCH
# The device variables a command that is not GPU work runs with, so that one which touches the GPU
# anyway fails by itself: every variable the ROCm, HIP and CUDA runtimes read to list devices.
HIDDEN_DEVICES = dict.fromkeys(process_environment.DEVICE_VISIBILITY_VARIABLES, "")
# The dispositions of commands left out by --no-gpu or --gpu-only.
SKIPPED_NO_GPU = "skipped_no_gpu"
SKIPPED_GPU_ONLY = "skipped_gpu_only"
SKIPPED_DISPOSITIONS = frozenset({SKIPPED_NO_GPU, SKIPPED_GPU_ONLY})
# How a command relates to the authority.
FREE = "free"  # runs without it: declared CPU, or its whole row proven GPU-free
DECLARED = "declared"  # a command its row declares as GPU work
WHOLE = "whole"  # a command of a row that does not say which of its commands use the GPU
# Time limits. They only rescue a hung job, so each lies well above the longest run observed:
# one Rust CubeCL test command took 1842 s and the single command that runs all Mojo GPU tests up
# to 9339 s. A row may carry its own limit (registry field gpu_time_limit_seconds).
DECLARED_COMMAND_LIMIT_SECONDS = 6 * 60 * 60
WHOLE_ROW_LIMIT_SECONDS = 12 * 60 * 60
POLL_SECONDS = 0.5
# A job that waits tells where it waits and who holds the authority this often.
NOTICE_SECONDS = 60.0
_COMMAND_CHARACTERS = 400
_REPLACED_ATTEMPTS = 3
# Set when the front door is interrupted: waiting jobs give up and no further command starts.
INTERRUPTED = threading.Event()


class GpuWaitCancelledError(BuildError):
    """A run-scoped cancellation stopped a job before or while waiting for the GPU authority."""

    def __init__(self, message: str) -> None:
        super().__init__(message, 130)


@dataclass(slots=True)
class Lease:
    """What a command holding the authority is given: lock descriptors, mode, and time limit.

    The caller reports how the command ended, for the log.
    """

    descriptor: int
    time_limit_seconds: float
    exit_status: int | None = None
    extra_descriptors: tuple[int, ...] = ()
    mode: str = "exclusive"
    slot: int | None = None
    overlapped: bool = False
    solo_rerun: bool = False

    @property
    def descriptors(self) -> tuple[int, ...]:
        """Every kernel-locked descriptor inherited by the supervised command."""
        return (self.descriptor, *self.extra_descriptors)


@dataclass(frozen=True, slots=True)
class Job:
    """One command asking for the authority: its scope, a short label and its command line."""

    scope: str
    label: str
    command: str
    limit_seconds: float | None = None
    exclusive: bool = False
    solo_rerun: bool = False


def _parent_of(pid: int) -> int:
    try:
        text = Path(f"/proc/{pid}/stat").read_text(encoding="ascii")
        return int(text[text.rfind(")") + 2 :].split()[1])
    except (OSError, ValueError, IndexError):
        return 0


def _has_open(pid: int, device: int, inode: int) -> bool:
    try:
        entries = list(os.scandir(f"/proc/{pid}/fd"))
    except OSError:
        return False
    for entry in entries:
        try:
            held = Path(entry.path).stat()
        except OSError:
            continue
        if stat.S_ISREG(held.st_mode) and (held.st_dev, held.st_ino) == (device, inode):
            return True
    return False


def holding_process(lock_path: Path) -> int | None:
    """This process or its nearest ancestor that has the lock file open, if any."""
    try:
        named = lock_path.stat()
    except FileNotFoundError:
        return None
    pid = os.getpid()
    while pid > 1:
        if _has_open(pid, named.st_dev, named.st_ino):
            return pid
        pid = _parent_of(pid)
    return None


def refuse_inherited_holder(lock_path: Path) -> None:
    """Refuse when this process or one of its ancestors has the lock file open.

    That is what a wrapper that holds the lock leaves behind, whether it handed the descriptor on
    (`flock FILE command`) or closed it in the child (`flock -o`, or a driver that starts the
    command with its descriptors closed). Waiting for a lock the caller holds would never end,
    and every other job would wait with it, so say so at once instead. A caller that only has the
    file open, without a lock, is refused too: that is rare, and never waiting is the safe side.
    """
    pid = holding_process(lock_path)
    if pid is not None:
        who = "This command" if pid == os.getpid() else f"Its ancestor process {pid}"
        raise BuildError(
            f"{who} has {lock_path} open, as under a wrapper that holds that lock (or inside "
            f"a command that holds the GPU authority), so it would wait for itself. Run it "
            f"without the wrapper, or unset {SWITCH}.",
            2,
        )


def require_wrapper(lock_path: Path, what: str) -> None:
    """Refuse a command the authority does not cover unless a wrapper holds it exclusively."""
    if holding_process(lock_path) is None:
        raise BuildError(
            f"{what} is not covered by the GPU authority. With {SWITCH} set, run it under "
            f"`flock {lock_path} ...`, or unset {SWITCH}.",
            2,
        )
    if gpu_slots.has_inherited_slot_lock(lock_path) is not None:
        raise BuildError(
            f"{what} requires exclusive GPU access, not a shared slot on {lock_path}. "
            "Run it under an exclusive wrapper.",
            2,
        )


def _sync_exclusive_marker(
    priority_dir: Path, *, active: bool, ready: bool, marker: Path | None
) -> Path | None:
    if not active:
        return marker
    if ready and marker is None:
        return gpu_slots.write_exclusive_marker(priority_dir)
    if not ready and marker is not None:
        gpu_slots.remove_exclusive_marker(marker)
        return None
    return marker


def _is_replaced_limit(lock_path: Path) -> BuildError:
    return BuildError(
        f"The GPU lock file {lock_path} was removed or replaced {_REPLACED_ATTEMPTS} "
        "times while waiting for it. It must never be deleted while jobs run.",
        3,
    )


@dataclass(frozen=True, slots=True)
class GpuAuthority:
    lock_path: Path
    time_limit_seconds: float | None = None
    priority: int = 0
    log_path: Path | None = None
    poll_seconds: float = POLL_SECONDS
    max_slots: int = gpu_slots.DEFAULT_MAX_SLOTS
    memory_reserve_bytes: Callable[[], int] | None = None
    read_mem_available_bytes: Callable[[], int] | None = None
    fresh_seconds: float = gpu_slots.DEFAULT_FRESH_SECONDS

    def __post_init__(self) -> None:
        if (
            isinstance(self.max_slots, bool)
            or not isinstance(self.max_slots, int)
            or self.max_slots < 1
        ):
            raise BuildError(f"{MAX_SLOTS_SWITCH} must be a positive whole number.", 2)

    def limit_for(self, job: Job) -> float:
        """The option's limit, else the job's own (its row's), else the default of its scope."""
        if self.time_limit_seconds is not None:
            return self.time_limit_seconds
        if job.limit_seconds is not None:
            return job.limit_seconds
        return DECLARED_COMMAND_LIMIT_SECONDS if job.scope == DECLARED else WHOLE_ROW_LIMIT_SECONDS

    @property
    def queue(self) -> GpuQueue:
        return GpuQueue(self.lock_path)

    @property
    def log(self) -> Path:
        return self.log_path or self.lock_path.with_name(f"{self.lock_path.name}.log")

    def require_lock_file(self) -> None:
        """The lock file must exist: a missing one is a wrong switch path, not a lock to create."""
        if not self.lock_path.is_file():
            raise BuildError(
                f"The GPU lock file {self.lock_path} (from {SWITCH}) does not exist. Create it "
                f"once, shared by every account, with: touch {self.lock_path} && "
                f"chmod 666 {self.lock_path}. Check the path if it should already be there, "
                "and never re-create the file while a job may be running (see ./kamerton "
                "gpu-status and the running processes first): a job holding the old file "
                "would not exclude a job that locks the new one.",
                2,
            )

    def _turn(
        self,
        ticket: gpu_queue.Ticket,
        since: float,
        cancel: threading.Event | None = None,
    ) -> Callable[[], bool]:
        """What a waiting job asks before each try; it also says now and then why it waits."""
        noticed = [time.monotonic()]

        def my_turn() -> bool:
            if INTERRUPTED.is_set():
                raise BuildError("Interrupted while waiting for the GPU authority.", 130)
            if cancel is not None and cancel.is_set():
                raise GpuWaitCancelledError("Cancelled while waiting for the GPU authority.")
            if time.monotonic() - noticed[0] >= NOTICE_SECONDS:
                noticed[0] = time.monotonic()
                holder = self.queue.status()["holder"]
                print(
                    f"still waiting for the GPU authority after {time.time() - since:.0f} s; "
                    f"held by {holder}",
                    file=sys.stderr,
                    flush=True,
                )
            return ticket.is_my_turn()

        return my_turn

    def _handle_claim_miss(self, reason: str | None, replaced_attempts: int) -> tuple[int, bool]:
        if reason == "missing_lock":
            self.require_lock_file()
        elif reason == "replaced":
            replaced_attempts += 1
            if replaced_attempts >= _REPLACED_ATTEMPTS:
                raise _is_replaced_limit(self.lock_path)
            return replaced_attempts, True
        return replaced_attempts, False

    def _admission_config(self, turn: Callable[[], bool]) -> gpu_slots.SharedAdmissionConfig:
        return gpu_slots.SharedAdmissionConfig(
            max_slots=self.max_slots,
            read_available=self.read_mem_available_bytes or gpu_slots.read_mem_available_bytes,
            reserve_bytes=self.memory_reserve_bytes or gpu_slots.memory_reserve_bytes,
            fresh_seconds=self.fresh_seconds,
            may_attempt=turn,
        )

    @contextmanager
    def _lock_claimed(
        self, turn: Callable[[], bool], *, post_exclusive_marker: bool = False
    ) -> Iterator[int]:
        """The kernel lock on the lock file, memory-floor checked and serialized with slots."""
        slots_dir, priority_dir = gpu_slots.slot_directories(self.lock_path)
        config = self._admission_config(turn)
        marker: Path | None = None
        descriptor: int | None = None
        replaced_attempts = 0
        try:
            while descriptor is None:
                ready = turn()
                active_multi = post_exclusive_marker or slots_dir.is_dir() or priority_dir.is_dir()
                marker = _sync_exclusive_marker(
                    priority_dir, active=active_multi, ready=ready, marker=marker
                )
                if ready:
                    descriptor, reason = gpu_slots.try_claim_exclusive_lock(
                        self.lock_path, config, serialize_admission=active_multi
                    )
                    if descriptor is not None:
                        break
                    if reason == "turn_lost":
                        marker = _sync_exclusive_marker(
                            priority_dir, active=active_multi, ready=False, marker=marker
                        )
                    else:
                        replaced_attempts, retry_now = self._handle_claim_miss(
                            reason, replaced_attempts
                        )
                        if retry_now:
                            continue
                time.sleep(self.poll_seconds)
            gpu_slots.remove_exclusive_marker(marker)
            marker = None
            yield descriptor
        finally:
            gpu_slots.remove_exclusive_marker(marker)
            if descriptor is not None:
                # Never call LOCK_UN post-spawn: surviving descendants retain the lock.
                os.close(descriptor)

    def _shared_claimed(self, turn: Callable[[], bool], record: JobRecord) -> gpu_slots.SlotClaim:
        config = self._admission_config(turn)
        metadata = {
            "pid": record.pid,
            "host": record.host,
            "job": record.job,
            "command": record.command,
        }
        replaced_attempts = 0
        while True:
            if turn():
                claim, reason = gpu_slots.try_claim_shared_slot(self.lock_path, config, metadata)
                if claim is not None:
                    return claim
                replaced_attempts, retry_now = self._handle_claim_miss(reason, replaced_attempts)
                if retry_now:
                    continue
            time.sleep(self.poll_seconds)

    @contextmanager
    def held(self, job: Job, *, cancel: threading.Event | None = None) -> Iterator[Lease]:
        """Wait in line for the counter, then hold a slot or exclusive lock for the body.

        When the body ends, one JSON line logs wait/hold times, mode, slot, overlap, and status.
        """
        self.require_lock_file()
        record = JobRecord.new(job.label, job.command[:_COMMAND_CHARACTERS], self.priority)
        print(f"waiting for the GPU authority {self.lock_path}", file=sys.stderr, flush=True)
        with ExitStack() as stack:
            ticket = stack.enter_context(self.queue.waiting(record))
            turn = self._turn(ticket, record.waiting_since, cancel)
            if self.max_slots > 1 and not job.exclusive:
                claim = self._shared_claimed(turn, record)
                admitted_shared: float | None = None
                shared_lease: Lease | None = None
                try:
                    ticket.withdraw()
                    admitted_shared = time.time()
                    shared_lease = Lease(
                        claim.gpu_fd,
                        self.limit_for(job),
                        extra_descriptors=(claim.slot_fd,),
                        mode="shared",
                        slot=claim.slot,
                        solo_rerun=job.solo_rerun,
                    )
                    print(
                        f"GPU authority slot {claim.slot}/{self.max_slots} held after "
                        f"{admitted_shared - record.waiting_since:.1f} s",
                        file=sys.stderr,
                        flush=True,
                    )
                    with self.queue.holding(
                        record, admitted_shared, shared_lease.time_limit_seconds
                    ):
                        yield shared_lease
                finally:
                    overlapped = gpu_slots.release_shared_slot(self.lock_path, claim)
                    if shared_lease is not None and admitted_shared is not None:
                        shared_lease.overlapped = overlapped
                        self._finish(record, admitted_shared, shared_lease)
                return
            slots_dir, priority_dir = gpu_slots.slot_directories(self.lock_path)
            post_marker = (
                self.max_slots > 1 or job.exclusive or slots_dir.is_dir() or priority_dir.is_dir()
            )
            descriptor = stack.enter_context(
                self._lock_claimed(turn, post_exclusive_marker=post_marker)
            )
            ticket.withdraw()
            # A job that still records holding at this point holds a lock file that is no
            # longer the one at this path (it was replaced): never run beside it.
            if self.queue.live_holders():
                raise BuildError(
                    f"Another job still holds the GPU authority on a different file than "
                    f"{self.lock_path}: the lock file was replaced while jobs ran.",
                    3,
                )
            admitted = time.time()
            lease = Lease(
                descriptor,
                self.limit_for(job),
                mode="exclusive",
                slot=None,
                overlapped=False,
                solo_rerun=job.solo_rerun,
            )
            print(
                f"GPU authority held after {admitted - record.waiting_since:.1f} s",
                file=sys.stderr,
                flush=True,
            )
            stack.enter_context(self.queue.holding(record, admitted, lease.time_limit_seconds))
            try:
                yield lease
            finally:
                self._finish(record, admitted, lease)

    def _finish(self, record: JobRecord, admitted: float, lease: Lease) -> None:
        gpu_queue.append_log(
            self.log,
            {
                "command": record.command,
                "job": record.job,
                "priority": record.priority,
                "wait_start": _utc(record.waiting_since),
                "admitted": _utc(admitted),
                "released": _utc(time.time()),
                "exit_status": lease.exit_status,
                "mode": lease.mode,
                "slot": lease.slot,
                "overlapped": lease.overlapped,
                "solo_rerun": lease.solo_rerun,
            },
        )

    def run(
        self,
        job: Job,
        command: Callable[[Lease | None], int],
        *,
        cancel: threading.Event | None = None,
    ) -> int:
        """Run a command under the authority unless its scope is free; return its exit status."""
        if cancel is not None and cancel.is_set():
            raise GpuWaitCancelledError("Cancelled before the command started.")
        if job.scope == FREE:
            return command(None)
        with self.held(job, cancel=cancel) as lease:
            if INTERRUPTED.is_set():
                raise BuildError("Interrupted before the command started.", 130)
            if cancel is not None and cancel.is_set():
                raise GpuWaitCancelledError("Cancelled before the command started.")
            lease.exit_status = command(lease)
            return lease.exit_status


def command_text(argv: Sequence[str]) -> str:
    """The command line for the log, without the leading `env` and its options and settings."""
    return shlex.join(process_environment.parse_env_prefix(argv).command)


@dataclass(frozen=True, slots=True)
class GpuPlan:
    """The authority and, per command of each listed component's gates, how it relates to it.

    Commands are matched by their registered command line, not by their place in a list, so
    reordering a gate cannot hand a command another command's scope.
    """

    authority: GpuAuthority
    scopes: Mapping[tuple[str, str], Mapping[tuple[str, ...], str]]
    limits: Mapping[str, float] = field(default_factory=dict)

    def job(self, component: str, gate: str, index: int, argv: Sequence[str]) -> Job:
        """The job for one registered command; one the plan does not list takes the authority."""
        listed = self.scopes.get((component, gate), {})
        scope = listed.get(tuple(argv), WHOLE)
        limit = self.limits.get(component)
        exclusive = scope != FREE and gpu_slots.is_gpu_timing_command(component, gate, argv)
        return Job(scope, f"{component}:{gate}:{index}", command_text(argv), limit, exclusive)


def hides_devices(scope: str, *, no_gpu: bool, authority_on: bool, gpu_only: bool = False) -> bool:
    """Whether a command runs with the GPU hidden.

    The no-GPU mode hides devices on every command that runs. With the authority on, or in the
    GPU-only mode, every command whose scope is free runs hidden.
    """
    return no_gpu or ((authority_on or gpu_only) and scope == FREE)


def _utc(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).isoformat(timespec="seconds")


def from_environment(
    time_limit_seconds: float | None, priority: int | None = None
) -> GpuAuthority | None:
    """The authority the switch names, or None when it is off."""
    named = os.environ.get(SWITCH)
    if named is None:
        if time_limit_seconds is not None or priority is not None:
            raise BuildError(
                f"--gpu-time-limit and --gpu-priority need {SWITCH}, which is not set.", 2
            )
        return None
    path = Path(named)
    if not path.is_absolute():
        raise BuildError(f"{SWITCH} must name an absolute lock file path, not {named!r}.", 2)
    if time_limit_seconds is not None and not (
        math.isfinite(time_limit_seconds) and time_limit_seconds > 0
    ):
        raise BuildError("--gpu-time-limit must be a positive, finite number of seconds.", 2)
    if priority is not None and abs(priority) > gpu_queue.PRIORITY_LIMIT:
        raise BuildError(f"--gpu-priority must lie within +/-{gpu_queue.PRIORITY_LIMIT}.", 2)
    log = os.environ.get(LOG_SWITCH)
    if log is not None and not Path(log).is_absolute():
        raise BuildError(f"{LOG_SWITCH} must name an absolute file path, not {log!r}.", 2)
    max_slots = gpu_slots.parse_max_slots()
    gpu_slots.memory_reserve_bytes()
    return GpuAuthority(
        path,
        time_limit_seconds,
        priority or 0,
        None if log is None else Path(log),
        max_slots=max_slots,
    )


def status(authority: GpuAuthority) -> dict[str, object]:
    """Who holds the authority and since when, who waits, active slots, and finished-job log."""
    slot_info = gpu_slots.active_slot_status(
        authority.lock_path,
        max_slots=authority.max_slots,
        fresh_seconds=authority.fresh_seconds,
    )
    return {**authority.queue.status(), **slot_info, "log": str(authority.log)}


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint (`python -m kamerton_build.gpu_authority`)."""
    return int(importlib.import_module("kamerton_build.gpu_cli").main(argv))


if __name__ == "__main__":
    raise SystemExit(main())
