"""In-process and cross-process lane locks with turnstile anti-starvation and child inheritance."""

from __future__ import annotations

import fcntl
import os
import stat
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path

from kamerton_build import gpu_authority
from kamerton_build.registry import BuildError

LANES_LOCK_SETTING = "KAMERTON_LANES_LOCK"
LANE_LOCK_POLL_SECONDS = 0.05
_LOCK_FILE_MODE = 0o666
_LOCK_DIR_MODE = 0o777
_CONFIG_EXIT_CODE = 2
_SIGINT_EXIT_CODE = 130
_DEFAULT_LOCK_DIRNAME = "kamerton-lanes"
_DEFAULT_LOCK_FILENAME = "machine.lanes"

_ACTIVE_LANE_FDS: ContextVar[tuple[int, ...]] = ContextVar("kamerton_active_lane_fds", default=())


def active_lane_descriptors() -> tuple[int, ...]:
    """Return open lane/turnstile descriptors held in this context for child supervision."""
    return _ACTIVE_LANE_FDS.get()


def check_wait_stop(cancel: threading.Event | None) -> None:
    """Stop waiting immediately on SIGINT/SIGTERM or fail-fast cancellation."""
    if gpu_authority.INTERRUPTED.is_set():
        raise BuildError(
            "Interrupted while waiting for machine concurrency slot.", _SIGINT_EXIT_CODE
        )
    if cancel is not None and cancel.is_set():
        raise gpu_authority.GpuWaitCancelledError(
            "Cancelled while waiting for machine concurrency slot."
        )


def lanes_lock_path(gpu_lock: Path) -> Path:
    """Shared/exclusive cross-process concurrency lock sibling beside the GPU lock file."""
    return gpu_lock.with_name(f"{gpu_lock.name}.lanes")


def turnstile_lock_path(lock_path: Path) -> Path:
    """Turnstile sibling preventing cross-process timing writers from starving under readers."""
    return lock_path.with_name(f"{lock_path.name}.turnstile")


def default_lanes_lock_path(gpu_lock: Path | None = None) -> Path:
    """Resolve the machine-wide lane lock even when KAMERTON_GPU_AUTHORITY is unset."""
    configured = os.environ.get(LANES_LOCK_SETTING)
    if configured is not None:
        path = Path(configured)
        if not path.is_absolute():
            raise BuildError(
                f"{LANES_LOCK_SETTING} must name an absolute lock file path, not {configured!r}.",
                _CONFIG_EXIT_CODE,
            )
        return path
    if gpu_lock is not None:
        return lanes_lock_path(gpu_lock)
    # Non-sticky 0o777 directory avoids Linux fs.protected_regular=1 cross-UID EACCES in /tmp.
    directory = Path(tempfile.gettempdir()) / _DEFAULT_LOCK_DIRNAME
    if directory.is_symlink():
        raise BuildError(
            f"lane lock directory {directory} must not be a symlink", _CONFIG_EXIT_CODE
        )
    directory.mkdir(mode=_LOCK_DIR_MODE, exist_ok=True)
    with suppress(OSError):
        directory.chmod(_LOCK_DIR_MODE)
    if not directory.is_dir() or directory.is_symlink():
        raise BuildError(
            f"lane lock directory {directory} is not a real directory", _CONFIG_EXIT_CODE
        )
    return directory / _DEFAULT_LOCK_FILENAME


def _open_shared_lock_file(path: Path) -> int:
    flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags, _LOCK_FILE_MODE)
    except OSError as error:
        raise BuildError(
            f"cannot open lane concurrency lock {path}: {error}", _CONFIG_EXIT_CODE
        ) from error
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise BuildError(f"lane concurrency lock {path} is not a regular file", _CONFIG_EXIT_CODE)
    with suppress(OSError):
        os.fchmod(descriptor, _LOCK_FILE_MODE)
    return descriptor


def _wait_poll(cancel: threading.Event | None) -> None:
    if cancel is not None:
        cancel.wait(LANE_LOCK_POLL_SECONDS)
    else:
        time.sleep(LANE_LOCK_POLL_SECONDS)


def _acquire_flock(descriptor: int, mode: int, *, cancel: threading.Event | None) -> None:
    while True:
        check_wait_stop(cancel)
        try:
            fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            _wait_poll(cancel)


def _try_flock(descriptor: int, mode: int) -> bool:
    try:
        fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


class FairRWLock:
    """Writer-preferring reader-writer lock so exclusive timing commands do not starve."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._readers = 0
        self._writer = False
        self._waiting_writers = 0

    @contextmanager
    def shared(self, *, cancel: threading.Event | None = None) -> Iterator[None]:
        with self._condition:
            while self._writer or self._waiting_writers > 0:
                check_wait_stop(cancel)
                self._condition.wait(timeout=LANE_LOCK_POLL_SECONDS)
            check_wait_stop(cancel)
            self._readers += 1
        try:
            yield
        finally:
            with self._condition:
                self._readers -= 1
                self._condition.notify_all()

    @contextmanager
    def try_shared(self) -> Iterator[bool]:
        with self._condition:
            if self._writer or self._waiting_writers > 0:
                acquired = False
            else:
                self._readers += 1
                acquired = True
        if not acquired:
            yield False
            return
        try:
            yield True
        finally:
            with self._condition:
                self._readers -= 1
                self._condition.notify_all()

    def wait_until_shared_ready(self, *, cancel: threading.Event | None = None) -> None:
        with self._condition:
            while self._writer or self._waiting_writers > 0:
                check_wait_stop(cancel)
                self._condition.wait(timeout=LANE_LOCK_POLL_SECONDS)
            check_wait_stop(cancel)

    @contextmanager
    def exclusive(self, *, cancel: threading.Event | None = None) -> Iterator[None]:
        with self._condition:
            self._waiting_writers += 1
            try:
                while self._writer or self._readers > 0:
                    check_wait_stop(cancel)
                    self._condition.wait(timeout=LANE_LOCK_POLL_SECONDS)
                check_wait_stop(cancel)
                self._writer = True
            finally:
                self._waiting_writers -= 1
        try:
            yield
        finally:
            with self._condition:
                self._writer = False
                self._condition.notify_all()


class CrossProcessLaneLock:
    """Turnstile-protected cross-process shared/exclusive lock exposing held fds to children."""

    def __init__(self, lock_path: Path) -> None:
        self.lock_path = lock_path
        self.turnstile_path = turnstile_lock_path(lock_path)

    @contextmanager
    def acquire(self, *, exclusive: bool, cancel: threading.Event | None = None) -> Iterator[None]:
        if exclusive:
            with self._acquire_exclusive(cancel=cancel):
                yield
        else:
            with self._acquire_shared(cancel=cancel):
                yield

    @contextmanager
    def _acquire_shared(self, *, cancel: threading.Event | None) -> Iterator[None]:
        turnstile_fd = _open_shared_lock_file(self.turnstile_path)
        lock_fd: int | None = None
        try:
            _acquire_flock(turnstile_fd, fcntl.LOCK_EX, cancel=cancel)
            try:
                lock_fd = _open_shared_lock_file(self.lock_path)
                _acquire_flock(lock_fd, fcntl.LOCK_SH, cancel=cancel)
            except BaseException:
                if lock_fd is not None:
                    os.close(lock_fd)
                raise
            finally:
                fcntl.flock(turnstile_fd, fcntl.LOCK_UN)
        finally:
            os.close(turnstile_fd)
        assert lock_fd is not None
        token = _ACTIVE_LANE_FDS.set((*_ACTIVE_LANE_FDS.get(), lock_fd))
        try:
            yield
        finally:
            _ACTIVE_LANE_FDS.reset(token)
            with suppress(OSError):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    @contextmanager
    def _acquire_exclusive(self, *, cancel: threading.Event | None) -> Iterator[None]:
        turnstile_fd = _open_shared_lock_file(self.turnstile_path)
        lock_fd: int | None = None
        try:
            _acquire_flock(turnstile_fd, fcntl.LOCK_EX, cancel=cancel)
            try:
                lock_fd = _open_shared_lock_file(self.lock_path)
                _acquire_flock(lock_fd, fcntl.LOCK_EX, cancel=cancel)
                token = _ACTIVE_LANE_FDS.set((*_ACTIVE_LANE_FDS.get(), turnstile_fd, lock_fd))
                try:
                    yield
                finally:
                    _ACTIVE_LANE_FDS.reset(token)
                    with suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
            finally:
                if lock_fd is not None:
                    os.close(lock_fd)
                with suppress(OSError):
                    fcntl.flock(turnstile_fd, fcntl.LOCK_UN)
        finally:
            os.close(turnstile_fd)

    @contextmanager
    def try_shared(self) -> Iterator[bool]:
        turnstile_fd = _open_shared_lock_file(self.turnstile_path)
        lock_fd: int | None = None
        acquired = False
        try:
            if _try_flock(turnstile_fd, fcntl.LOCK_EX):
                try:
                    lock_fd = _open_shared_lock_file(self.lock_path)
                    acquired = _try_flock(lock_fd, fcntl.LOCK_SH)
                finally:
                    fcntl.flock(turnstile_fd, fcntl.LOCK_UN)
        finally:
            os.close(turnstile_fd)
        if not acquired:
            if lock_fd is not None:
                os.close(lock_fd)
            yield False
            return
        assert lock_fd is not None
        token = _ACTIVE_LANE_FDS.set((*_ACTIVE_LANE_FDS.get(), lock_fd))
        try:
            yield True
        finally:
            _ACTIVE_LANE_FDS.reset(token)
            with suppress(OSError):
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            os.close(lock_fd)

    def wait_until_shared_ready(self, *, cancel: threading.Event | None = None) -> None:
        while True:
            check_wait_stop(cancel)
            with self.try_shared() as ready:
                if ready:
                    return
            _wait_poll(cancel)
