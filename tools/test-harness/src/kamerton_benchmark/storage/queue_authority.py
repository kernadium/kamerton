"""Kernel-held shared resource and queue-runner authority, never PID-file ownership."""

from __future__ import annotations

import fcntl
import os
import stat
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path
from typing import NamedTuple

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    open_authenticated_directory,
    parse_json_bytes,
)

MACHINE_LOCK_ENV = "KAMERTON_BENCHMARK_MACHINE_LOCK"
LOCK_ARMED_SCHEMA = "kamerton.lock-armed/v1"
LOCK_OPERATOR_HOLD_SCHEMA = "kamerton.lock-operator-hold/v1"
_OPERATOR_HOLD_MAX_BYTES = 4096
_OPERATOR_HOLD_MAX_REASON_CHARS = 512
_OPERATOR_HOLD_MESSAGE = (
    "engine processes did not exit after stop; locks kept held; a person is needed"
)
_PROC_STAT_STATE_INDEX = 0
_PROC_STAT_PGRP_INDEX = 2
_PROC_STAT_STARTTIME_INDEX = 19
_DEAD_PROC_STATES = frozenset({b"Z", b"X", b"x"})
_HELD_DESCRIPTORS: ContextVar[tuple[int, ...]] = ContextVar("benchmark_locks", default=())
_QUARANTINED_DESCRIPTORS: list[int] = []


class _ProcRecord(NamedTuple):
    pid: int
    starttime: int
    owned_pgid: int | None


def release_operator_held_locks() -> int:
    """Close operator-quarantined lock descriptors (test cleanup helper only)."""
    released = 0
    while _QUARANTINED_DESCRIPTORS:
        descriptor = _QUARANTINED_DESCRIPTORS.pop()
        with suppress(OSError):
            os.close(descriptor)
        released += 1
    return released


def _descriptor_is_writable(descriptor: int) -> bool:
    return (fcntl.fcntl(descriptor, fcntl.F_GETFL) & os.O_ACCMODE) != os.O_RDONLY


def _pwrite_all(descriptor: int, payload: bytes) -> None:
    view = memoryview(payload)
    offset = 0
    while offset < len(view):
        written = os.pwrite(descriptor, view[offset:], offset)
        if written <= 0:
            raise OSError("short write while persisting lock state marker")
        offset += written


def _read_proc_stat(pid: int) -> tuple[bytes, int, int] | None:
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
    except FileNotFoundError, ProcessLookupError:
        return None
    close = raw.rfind(b")")
    if close < 0 or raw[close + 1 : close + 2] != b" ":
        raise OSError(f"malformed /proc/{pid}/stat")
    fields = raw[close + 2 :].split()
    if len(fields) <= _PROC_STAT_STARTTIME_INDEX:
        raise OSError(f"truncated /proc/{pid}/stat")
    try:
        return (
            fields[_PROC_STAT_STATE_INDEX],
            int(fields[_PROC_STAT_PGRP_INDEX]),
            int(fields[_PROC_STAT_STARTTIME_INDEX]),
        )
    except ValueError as caught_error:
        raise OSError(f"unparseable /proc/{pid}/stat") from caught_error


def _current_process_record(pid: int) -> _ProcRecord | None:
    observed = _read_proc_stat(pid)
    if observed is None or observed[0] in _DEAD_PROC_STATES:
        return None
    state_pgrp, starttime = observed[1], observed[2]
    owned_pgid = state_pgrp if state_pgrp == pid else None
    return _ProcRecord(pid, starttime, owned_pgid)


def _proc_record_json(record: _ProcRecord) -> JsonObject:
    return {
        "pid": record.pid,
        "starttime": record.starttime,
        "owned_pgid": record.owned_pgid,
    }


def _parse_proc_record(raw: object) -> _ProcRecord | None:
    if not isinstance(raw, dict) or set(raw) != {"pid", "starttime", "owned_pgid"}:
        return None
    pid, starttime, owned_pgid = raw["pid"], raw["starttime"], raw["owned_pgid"]
    if (
        type(pid) is not int
        or pid <= 0
        or type(starttime) is not int
        or starttime < 0
        or (owned_pgid is not None and (type(owned_pgid) is not int or owned_pgid <= 0))
    ):
        return None
    return _ProcRecord(pid, starttime, owned_pgid)


def _parse_armed_records(
    document: JsonObject,
) -> tuple[_ProcRecord, tuple[_ProcRecord, ...]] | None:
    if document.get("schema") != LOCK_ARMED_SCHEMA or document.get("status") != "armed":
        return None
    owner = _parse_proc_record(document.get("owner"))
    raw_tracked = document.get("tracked")
    if owner is None or not isinstance(raw_tracked, list):
        return None
    tracked: list[_ProcRecord] = []
    for item in raw_tracked:
        parsed = _parse_proc_record(item)
        if parsed is None:
            return None
        tracked.append(parsed)
    return owner, tuple(tracked)


def _armed_payload(owner: _ProcRecord, tracked: tuple[_ProcRecord, ...]) -> bytes:
    tracked_json: list[JsonValue] = [_proc_record_json(item) for item in tracked]
    return canonical_json_bytes(
        {
            "schema": LOCK_ARMED_SCHEMA,
            "status": "armed",
            "owner": _proc_record_json(owner),
            "tracked": tracked_json,
        }
    )


def _live_proc_pgids(owned_pgids: set[int]) -> set[int]:
    if not owned_pgids:
        return set()
    live: set[int] = set()
    with os.scandir("/proc") as entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            observed = _read_proc_stat(int(entry.name))
            if (
                observed is not None
                and observed[0] not in _DEAD_PROC_STATES
                and observed[1] in owned_pgids
            ):
                live.add(observed[1])
    return live


def _proc_record_alive(record: _ProcRecord, live_pgids: set[int]) -> bool:
    observed = _read_proc_stat(record.pid)
    if (
        observed is not None
        and observed[2] == record.starttime
        and observed[0] not in _DEAD_PROC_STATES
    ):
        return True
    return record.owned_pgid is not None and record.owned_pgid in live_pgids


def _recorded_processes_absent(records: tuple[_ProcRecord, ...]) -> bool:
    owned_pgids = {record.owned_pgid for record in records if record.owned_pgid is not None}
    live_pgids = _live_proc_pgids(owned_pgids)
    return not any(_proc_record_alive(record, live_pgids) for record in records)


def _bounded_hold_payload(reason: str) -> bytes:
    limit = _OPERATOR_HOLD_MAX_REASON_CHARS
    while True:
        trimmed = reason if len(reason) <= limit else reason[: max(0, limit - 3)] + "..."
        payload = canonical_json_bytes(
            {
                "schema": LOCK_OPERATOR_HOLD_SCHEMA,
                "status": "operator_intervention_required",
                "reason": trimmed,
                "message": _OPERATOR_HOLD_MESSAGE,
            }
        )
        if len(payload) <= _OPERATOR_HOLD_MAX_BYTES or limit <= 0:
            return payload
        limit //= 2


def _handle_armed_marker(
    descriptor: int, code: str, parsed: tuple[_ProcRecord, tuple[_ProcRecord, ...]]
) -> None:
    owner, tracked = parsed
    try:
        absent = _recorded_processes_absent((owner, *tracked))
    except OSError as caught_error:
        raise BenchmarkError(
            code,
            f"cannot verify whether armed lock processes exited ({caught_error}); "
            "inspect surviving engine processes and clear the lock manually; a person is needed",
        ) from caught_error
    if absent:
        if _descriptor_is_writable(descriptor):
            _clear_armed_marker(descriptor, code)
        return
    raise BenchmarkError(
        code,
        "lock still holds an armed marker with surviving processes; "
        "inspect surviving engine processes and clear the lock manually; a person is needed",
    )


def _require_no_operator_hold(descriptor: int, code: str) -> None:
    try:
        metadata = os.fstat(descriptor)
        raw = os.pread(descriptor, _OPERATOR_HOLD_MAX_BYTES + 1, 0)
    except OSError as caught_error:
        raise BenchmarkError(
            code,
            f"cannot verify operator hold state on lock ({caught_error}); "
            "inspect surviving engine processes and clear the lock manually; a person is needed",
        ) from caught_error
    if metadata.st_size == 0 and raw == b"":
        return
    document: JsonObject | None = None
    if len(raw) <= _OPERATOR_HOLD_MAX_BYTES:
        with suppress(BenchmarkError):
            document = parse_json_bytes(raw, "lock operator hold")
    if (
        document is not None
        and document.get("schema") == LOCK_OPERATOR_HOLD_SCHEMA
        and isinstance(document.get("reason"), str)
    ):
        raise BenchmarkError(
            code,
            f"lock is held after surviving engine processes ({document['reason']}); "
            "a person is needed",
        )
    if document is not None and document.get("schema") == LOCK_ARMED_SCHEMA:
        parsed = _parse_armed_records(document)
        if parsed is not None:
            _handle_armed_marker(descriptor, code, parsed)
            return
    raise BenchmarkError(
        code,
        "lock file has an unreadable or damaged operator hold marker; "
        "inspect surviving engine processes and clear the lock manually; a person is needed",
    )


def _write_armed_marker(descriptor: int, code: str) -> None:
    """Persist the conservative in-use marker before launching work; refuse if non-durable."""
    try:
        owner = _current_process_record(os.getpid())
        if owner is None:
            raise OSError("cannot observe current process in /proc")
        payload = _armed_payload(owner, ())
        _pwrite_all(descriptor, payload)
        os.ftruncate(descriptor, len(payload))
        os.fsync(descriptor)
    except OSError as caught_error:
        raise BenchmarkError(
            code,
            f"cannot persist durable lock armed marker ({caught_error}); "
            "refusing to launch work until the lock filesystem is writable",
        ) from caught_error


def _clear_armed_marker(descriptor: int, code: str) -> None:
    """Clear the armed marker back to empty only after verified safe completion."""
    try:
        os.ftruncate(descriptor, 0)
        os.fsync(descriptor)
    except OSError as caught_error:
        raise BenchmarkError(
            code,
            f"cannot clear durable lock armed marker ({caught_error}); "
            "verify no engine processes remain and clear the lock manually; a person is needed",
        ) from caught_error


def clear_armed_authority_lock(descriptor: int) -> None:
    """Clear an inherited armed marker after subreaper supervision proves zero survivors."""
    try:
        if not _descriptor_is_writable(descriptor):
            return
        raw = os.pread(descriptor, _OPERATOR_HOLD_MAX_BYTES + 1, 0)
        if len(raw) > _OPERATOR_HOLD_MAX_BYTES:
            return
        document = parse_json_bytes(raw, "lock armed marker")
        if _parse_armed_records(document) is None:
            return
        os.ftruncate(descriptor, 0)
        os.fsync(descriptor)
    except OSError, BenchmarkError:
        return


def _append_armed_descendant(descriptor: int, child: _ProcRecord) -> None:
    raw = os.pread(descriptor, _OPERATOR_HOLD_MAX_BYTES + 1, 0)
    if len(raw) > _OPERATOR_HOLD_MAX_BYTES:
        return
    parsed = _parse_armed_records(parse_json_bytes(raw, "lock armed marker"))
    if parsed is None:
        return
    owner, existing = parsed
    owned_pgids = {item.owned_pgid for item in existing if item.owned_pgid is not None}
    live_pgids = _live_proc_pgids(owned_pgids)
    retained = [item for item in existing if _proc_record_alive(item, live_pgids)]
    if child not in retained:
        retained.append(child)
    payload = _armed_payload(owner, tuple(retained))
    if len(payload) > _OPERATOR_HOLD_MAX_BYTES:
        raise OSError("armed lock descendant list exceeds byte budget")
    _pwrite_all(descriptor, payload)
    os.ftruncate(descriptor, len(payload))
    os.fsync(descriptor)


def record_armed_descendant(descriptors: tuple[int, ...], pid: int) -> None:
    """Record a launched child's identity and owned PGID on held armed locks in place."""
    if not descriptors:
        return
    try:
        child = _current_process_record(pid)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_MEASUREMENT_LOCK",
            f"cannot inspect launched process {pid} for lock tracking ({caught_error})",
        ) from caught_error
    if child is None:
        return
    for descriptor in descriptors:
        if not _descriptor_is_writable(descriptor):
            continue
        try:
            _append_armed_descendant(descriptor, child)
        except OSError as caught_error:
            raise BenchmarkError(
                "BENCH_MEASUREMENT_LOCK",
                f"cannot persist launched process {pid} on armed lock ({caught_error})",
            ) from caught_error


def _write_operator_hold(descriptor: int, reason: str) -> None:
    """Overwrite in place without truncating to zero first so failure keeps the armed marker."""
    payload = _bounded_hold_payload(reason)
    try:
        _pwrite_all(descriptor, payload)
        os.ftruncate(descriptor, len(payload))
        os.fsync(descriptor)
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_DESCENDANT_CLEANUP",
            f"{reason}; failed to persist operator hold marker on lock ({caught_error}); "
            "durable armed marker remains on disk; keep the shared machine offline, inspect "
            "surviving engine processes, and clear the lock manually; a person is needed",
        ) from caught_error


def inherited_authority_descriptors() -> tuple[int, ...]:
    """Supervision receives these handles so controller death cannot admit overlap."""
    return _HELD_DESCRIPTORS.get()


@contextmanager
def adopt_authority_descriptors(descriptors: tuple[int, ...]) -> Iterator[None]:
    """Bind inherited authority descriptors in a supervising worker process."""
    token = _HELD_DESCRIPTORS.set(descriptors)
    try:
        yield
    finally:
        _HELD_DESCRIPTORS.reset(token)


def observe_held_lock(acquisition: JsonObject) -> JsonObject:
    """Re-observe the live open description and its currently named path, not a PID file."""
    for descriptor in inherited_authority_descriptors():
        metadata = os.fstat(descriptor)
        if (metadata.st_dev, metadata.st_ino) != (acquisition["device"], acquisition["inode"]):
            continue
        try:
            named = Path(str(acquisition["resolved_path"])).stat(follow_symlinks=False)
        except OSError:
            named = None
        return {
            "device": metadata.st_dev,
            "inode": metadata.st_ino,
            "link_count": metadata.st_nlink,
            "path_device": None if named is None else named.st_dev,
            "path_inode": None if named is None else named.st_ino,
            "valid": named is not None
            and stat.S_ISREG(named.st_mode)
            and metadata.st_nlink == named.st_nlink == 1
            and (metadata.st_dev, metadata.st_ino) == (named.st_dev, named.st_ino),
        }
    raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "measurement descriptor is not held")


def _lock_exclusively(
    descriptor: int,
    code: str,
    poll_seconds: float | None,
    may_attempt: Callable[[], bool] | None,
) -> None:
    """Take the kernel lock now, or (with poll_seconds) when it is free and it is our turn."""
    if poll_seconds is None and may_attempt is not None:
        raise BenchmarkError(code, "a turn check needs a poll interval")
    while True:
        try:
            if may_attempt is None or may_attempt():
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
        except BlockingIOError as caught_error:
            if poll_seconds is None:
                raise BenchmarkError(code, "shared execution resource is locked") from caught_error
        time.sleep(poll_seconds or 0)


@contextmanager
def claim_descriptor(
    descriptor: int,
    code: str,
    *,
    shared_file: bool = False,
    poll_seconds: float | None = None,
    may_attempt: Callable[[], bool] | None = None,
) -> Iterator[os.stat_result]:
    """Claim an already rooted lock without truncating it or trusting recorded PIDs.

    By default a held lock is refused at once. With poll_seconds the claim waits, trying again
    that often: a waiter that dies simply stops trying, so it never blocks the next one.
    may_attempt, asked before each try, lets a queue decide whose turn it is to try; the kernel
    lock still decides who holds, so a wrong answer can only change the order, never admit two.
    A shared_file lock is created by one account and used by several, so it is not required to be
    owned by this account or private to it.
    """
    keep_locked = False
    try:
        metadata = os.fstat(descriptor)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or (not shared_file and (metadata.st_uid != os.getuid() or metadata.st_mode & 0o077))
            or metadata.st_nlink != 1
        ):
            raise BenchmarkError(code, "lock ownership, mode, type, or link count differs")
        _lock_exclusively(descriptor, code, poll_seconds, may_attempt)
        _require_no_operator_hold(descriptor, code)
        writable = _descriptor_is_writable(descriptor)
        if writable:
            _write_armed_marker(descriptor, code)
        token = _HELD_DESCRIPTORS.set((*_HELD_DESCRIPTORS.get(), descriptor))
        try:
            yield metadata
        except BenchmarkError as caught_error:
            if caught_error.code == "BENCH_DESCENDANT_CLEANUP":
                _QUARANTINED_DESCRIPTORS.append(descriptor)
                keep_locked = True
                if writable:
                    _write_operator_hold(descriptor, str(caught_error))
            raise
        finally:
            _HELD_DESCRIPTORS.reset(token)
            if writable and not keep_locked:
                _clear_armed_marker(descriptor, code)
    finally:
        # Do not LOCK_UN: the supervising child retains the same open description
        # through cleanup if the controller exits or is killed. On descendant cleanup
        # failure, keep the lock descriptor held and quarantined for an operator.
        if not keep_locked:
            os.close(descriptor)


def open_lock_file(declared: Path, *, create: bool = True) -> int:
    """Open the named lock file without following a final symlink; create it unless told not to.

    A lock that must already exist (one several jobs share) is opened with create=False, so a
    wrong path is an error instead of a private lock nobody else uses.
    """
    if not create:
        # Nothing is created, not even a missing folder on the way.
        return os.open(declared, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    parent = open_authenticated_directory(declared.parent)
    try:
        return os.open(
            declared.name,
            os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW,
            0o600,
            dir_fd=parent,
        )
    finally:
        os.close(parent)


@contextmanager
def machine_lock(path: Path | None = None) -> Iterator[JsonObject]:
    """The caller must select the same absolute mounted path in both containers."""
    supplied = os.environ.get(MACHINE_LOCK_ENV) if path is None else os.fspath(path)
    if supplied is None or not Path(supplied).is_absolute():
        raise BenchmarkError(
            "BENCH_MEASUREMENT_LOCK", f"{MACHINE_LOCK_ENV} must name a shared absolute lock path"
        )
    declared = Path(supplied)
    descriptor = open_lock_file(declared)
    with claim_descriptor(descriptor, "BENCH_MEASUREMENT_LOCK") as metadata:
        yield {
            "resolved_path": os.fspath(declared),
            "device": metadata.st_dev,
            "inode": metadata.st_ino,
            "owner_uid": metadata.st_uid,
            "handle_noninheritable": not os.get_inheritable(descriptor),
            "authority_status": "selected_for_development_MEAS_LOCK",
        }
