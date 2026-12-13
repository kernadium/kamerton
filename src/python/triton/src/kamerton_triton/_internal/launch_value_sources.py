"""Ownership of the staged host sources of queued launch-value copies, per device.

torch_backend stages each GPU launch value in pinned host memory and queues a non-blocking copy
behind the work already on the device's current stream. The copy reads its source only when the
stream reaches it, after the call has returned, so every source stays referenced here, and the
host allocator can neither free nor reuse it, until torch_backend observes that device's stream
complete: a blocking control-flag read or a publication synchronize. Each launch stages a fresh
source, so a later launch never overwrites one an earlier copy may still read. Sources are opaque
here; this module imports no framework.
"""

from __future__ import annotations

from collections.abc import Hashable
from threading import Lock
from typing import final


@final
class LaunchValueSources:
    """Staged sources per device, oldest first, until that device's stream is known complete."""

    __slots__ = ("_lock", "_owned")

    def __init__(self) -> None:
        self._lock = Lock()
        self._owned: dict[Hashable, list[object]] = {}

    def keep[StagedSource](self, device: Hashable, source: StagedSource) -> StagedSource:
        """Own one staged source until the device's stream completes, and return it."""

        with self._lock:
            self._owned.setdefault(device, []).append(source)
        return source

    def owned(self, device: Hashable) -> tuple[object, ...]:
        """Return the sources still owned for the device, oldest first."""

        with self._lock:
            return tuple(self._owned.get(device, ()))

    def release(self, device: Hashable) -> None:
        """Drop the sources of every copy that the device's completed stream has read."""

        with self._lock:
            self._owned.pop(device, None)


LAUNCH_VALUE_SOURCES = LaunchValueSources()
