"""Run-scoped cancellation state shared by forwarded and supervised child commands."""

from __future__ import annotations

import signal
import subprocess
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from threading import Event, RLock
from typing import cast

from . import command_supervisor

# The exit status of a command stopped or skipped after an earlier failure triggered fail-fast.
CANCELLED_EXIT = command_supervisor.SIGNAL_EXIT_BASE + signal.SIGTERM


class CommandCancelledError(RuntimeError):
    """Raised when an active cancellation refuses a command before launch."""


class RunCancellation:
    """Run-scoped cancellation that blocks new launches and stops active supervised children."""

    def __init__(self) -> None:
        self._lock = RLock()
        self.event = Event()
        self._children: set[subprocess.Popen[bytes]] = set()
        self._signalled: set[subprocess.Popen[bytes]] = set()
        self._local = threading.local()

    @property
    def cancelled(self) -> bool:
        return self.event.is_set()

    @property
    def last_stopped_in_flight(self) -> bool:
        return bool(getattr(self._local, "stopped_in_flight", False))

    def record_stopped_in_flight(self, stopped: bool) -> None:
        self._local.stopped_in_flight = stopped

    def was_signalled(self, child: subprocess.Popen[bytes]) -> bool:
        with self._lock:
            return child in self._signalled

    def register(self, child: subprocess.Popen[bytes]) -> bool:
        """Track a running supervisor; signal it at once if cancellation already fired."""
        with self._lock:
            self._children.add(child)
            if not self.event.is_set():
                return True
            if child.poll() is None:
                self._signalled.add(child)
        with suppress(ProcessLookupError):
            child.send_signal(signal.SIGTERM)
        return False

    def unregister(self, child: subprocess.Popen[bytes]) -> None:
        with self._lock:
            self._children.discard(child)
            self._signalled.discard(child)

    def trigger(self) -> None:
        """Mark the run cancelled and signal every active supervisor to stop its process tree."""
        with self._lock:
            self.event.set()
            running = tuple(self._children)
            for child in running:
                if child.poll() is None:
                    self._signalled.add(child)
        for child in running:
            with suppress(ProcessLookupError):
                child.send_signal(signal.SIGTERM)


_ACTIVE_CANCELLATION = threading.local()
_CANCELLATIONS: dict[RunCancellation, int] = {}
SUPERVISION_LOCK = RLock()


def active_cancellations() -> tuple[RunCancellation, ...]:
    """Snapshot every run-scoped cancellation currently bound on an executing thread."""
    with SUPERVISION_LOCK:
        return tuple(_CANCELLATIONS)


def current_cancellation() -> RunCancellation | None:
    """The active run-scoped cancellation token on this thread, if any."""
    return cast(RunCancellation | None, getattr(_ACTIVE_CANCELLATION, "token", None))


@contextmanager
def using_cancellation(cancel: RunCancellation | None) -> Iterator[None]:
    """Bind a run-scoped cancellation token on this thread for forwarded child launches."""
    previous = current_cancellation()
    _ACTIVE_CANCELLATION.token = cancel
    if cancel is not None:
        with SUPERVISION_LOCK:
            _CANCELLATIONS[cancel] = _CANCELLATIONS.get(cancel, 0) + 1
    try:
        yield
    finally:
        if cancel is not None:
            with SUPERVISION_LOCK:
                remaining = _CANCELLATIONS.get(cancel, 0) - 1
                if remaining > 0:
                    _CANCELLATIONS[cancel] = remaining
                else:
                    _CANCELLATIONS.pop(cancel, None)
        _ACTIVE_CANCELLATION.token = previous
