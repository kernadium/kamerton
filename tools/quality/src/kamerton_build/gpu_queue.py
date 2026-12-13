"""The waiting line, holder record and log of the GPU authority: small files beside the lock file.

These files only order the waiting and report who has what. The kernel lock alone grants the GPU,
so a mistake here can change the order but never put two jobs on the GPU. Every file is created
by a job and read by any account, in any container that sees the same directory: a job keeps a
kernel lock on its own ticket (while it waits) or holder record (while it holds), so a file whose
lock is free belongs to a job that is gone, and a waiting job that stopped polling has an old
modification time. A file of another account that cannot be removed stays on disk and is ignored.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import stat
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# A waiting job refreshes its ticket at every poll; one silent for this long no longer counts.
HEARTBEAT_SECONDS = 15.0
# Priorities run from -PRIORITY_LIMIT to PRIORITY_LIMIT; higher goes first.
PRIORITY_LIMIT = 999_999
_PRIORITY_DIGITS = 8
_SHARED_MODE = 0o666
_RECORD_BYTES = 65536


@dataclass(frozen=True, slots=True)
class JobRecord:
    """What a job tells the others about itself."""

    job: str
    command: str
    priority: int
    host: str
    pid: int
    waiting_since: float

    @classmethod
    def new(cls, job: str, command: str, priority: int) -> JobRecord:
        return cls(job, command, priority, socket.gethostname(), os.getpid(), time.time())


def _read_json(path: Path) -> dict[str, Any] | None:
    """A record of a job, if the file is a regular file holding a JSON object."""
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        value = json.loads(os.read(descriptor, _RECORD_BYTES))
    except (OSError, ValueError):
        return None
    finally:
        os.close(descriptor)
    return value if isinstance(value, dict) else None


def _owner_holds_lock(path: Path) -> tuple[bool, float]:
    """Whether the job that made a file still holds its lock, and the file's age in seconds.

    Only a regular file counts, so a pipe or link planted in the folder cannot stall anyone. The
    file of a gone owner is removed when its account may remove it.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return False, 0.0
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            return False, 0.0
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True, time.time() - metadata.st_mtime
        with suppress(OSError):
            path.unlink()
        return False, 0.0
    finally:
        os.close(descriptor)


def _owner_is_waiting(path: Path) -> bool:
    """Whether a ticket's owner is alive and polling."""
    alive, age = _owner_holds_lock(path)
    return alive and age < HEARTBEAT_SECONDS


def lock_is_held(lock_path: Path) -> bool:
    """Whether any exclusive or shared job holds the kernel lock now, without retaining it."""
    try:
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(descriptor)
    return False


def _lock_held_shared(lock_path: Path) -> bool:
    """Whether the kernel lock is currently held in shared (LOCK_SH) mode."""
    try:
        descriptor = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC)
    except FileNotFoundError:
        return False
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            return False
        try:
            fcntl.flock(descriptor, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    finally:
        os.close(descriptor)


class Ticket:
    """One waiting job's place in the line: a locked file named so that names sort in line order."""

    def __init__(self, directory: Path, descriptor: int, path: Path) -> None:
        self.directory = directory
        self.descriptor = descriptor
        self.path = path

    def is_my_turn(self) -> bool:
        """Refresh this ticket, then say whether every ticket ahead of it is gone or silent."""
        with suppress(OSError):
            os.utime(self.path)
        for entry in sorted(self.directory.glob("[0-9]*.json")):
            if entry == self.path:
                return True
            if _owner_is_waiting(entry):
                return False
        return True

    def withdraw(self) -> None:
        """Leave the line, at once when the lock is won and at the latest when waiting ends."""
        if self.descriptor >= 0:
            with suppress(OSError):
                self.path.unlink()
            os.close(self.descriptor)
            self.descriptor = -1


class GpuQueue:
    """The line, the holder record and the status report for one lock file."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.directory = lock_path.with_name(f"{lock_path.name}.queue")

    def _prepare(self) -> None:
        self.directory.mkdir(exist_ok=True)
        with suppress(PermissionError):
            self.directory.chmod(0o1777)  # every account adds its own tickets here

    @contextmanager
    def waiting(self, record: JobRecord) -> Iterator[Ticket]:
        """Join the line, ordered by priority (higher first) and then by arrival."""
        self._prepare()
        unique = uuid.uuid4().hex[:12]
        name = (
            f"{PRIORITY_LIMIT + 1 - record.priority:0{_PRIORITY_DIGITS}d}"
            f"-{time.time_ns():020d}-{unique}.json"
        )
        temporary = self.directory / f".{unique}.tmp"
        descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600)
        os.write(descriptor, json.dumps(asdict(record)).encode())
        os.fchmod(descriptor, _SHARED_MODE)
        # Locked before it becomes visible, so an observer never sees a live ticket unlocked.
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        ticket = Ticket(self.directory, descriptor, self.directory / name)
        temporary.rename(ticket.path)
        try:
            yield ticket
        finally:
            ticket.withdraw()

    @contextmanager
    def holding(self, record: JobRecord, admitted: float, limit_seconds: float) -> Iterator[None]:
        """Show this job as the holder while it holds; best effort, never a reason to fail."""
        values = {**asdict(record), "admitted": admitted, "time_limit_seconds": limit_seconds}
        unique = uuid.uuid4().hex[:12]
        path = self.directory / f"holder-{unique}.json"
        temporary = self.directory / f".{unique}.holder.tmp"
        descriptor = -1
        with suppress(OSError):
            # Locked before it gets its final name, so a reader never sees a live record unlocked.
            descriptor = os.open(
                temporary, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC, 0o600
            )
            os.write(descriptor, json.dumps(values).encode())
            os.fchmod(descriptor, _SHARED_MODE)
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            temporary.rename(path)
        if descriptor >= 0 and not path.is_file():
            with suppress(OSError):
                temporary.unlink()
            os.close(descriptor)
            descriptor = -1
        try:
            yield
        finally:
            if descriptor >= 0:
                with suppress(OSError):
                    path.unlink()
                os.close(descriptor)

    def live_holders(self) -> list[dict[str, Any]]:
        """The records of jobs that still hold; at most one while the lock file is one file."""
        found = []
        for entry in sorted(self.directory.glob("holder-*.json")):
            record = _read_json(entry)
            if record is not None and _owner_holds_lock(entry)[0]:
                found.append(record)
        return found

    def status(self, now: float | None = None) -> dict[str, Any]:
        """Who holds the lock and since when, and who waits, in the order they will be tried.

        Reading also removes the files of jobs that are gone, where the account may.
        """
        now = time.time() if now is None else now
        held = lock_is_held(self.lock_path)
        holders = self.live_holders()
        for live in holders:
            live["held_seconds"] = round(now - live.get("admitted", now), 1)
        holder: dict[str, Any] | None = holders[0] if holders else None
        if holder is None and held:
            holder = {"note": "held by a process that did not use the queue"}
        if len(holders) > 1 and not _lock_held_shared(self.lock_path):
            warning = f"{len(holders)} jobs record that they hold it"
            holder = {**holders[0], "warning": warning}
        waiting: list[dict[str, Any]] = []
        for entry in sorted(self.directory.glob("[0-9]*.json")):
            record = _read_json(entry)
            if record is not None and _owner_is_waiting(entry):
                record["position"] = len(waiting) + 1
                record["waiting_seconds"] = round(now - record.get("waiting_since", now), 1)
                waiting.append(record)
        return {
            "lock": str(self.lock_path),
            "state": "held" if held else "free",
            "holder": holder if held else None,
            "waiting": waiting,
        }


def append_log(log_path: Path, entry: dict[str, Any]) -> None:
    """Append one line for a finished job; a failure to log is reported, never fatal."""
    line = json.dumps(entry, sort_keys=True) + "\n"
    try:
        descriptor = os.open(
            log_path, os.O_CREAT | os.O_WRONLY | os.O_APPEND | os.O_CLOEXEC, _SHARED_MODE
        )
        try:
            with suppress(OSError):
                os.fchmod(descriptor, _SHARED_MODE)  # every account must be able to append
            os.write(descriptor, line.encode())
        finally:
            os.close(descriptor)
    except OSError as error:
        print(
            f"GPU authority: the log line was not written to {log_path}: {error}", file=sys.stderr
        )
