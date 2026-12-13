"""Explicit loaded-model lifetime for IREE device connections and compiled programs."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import final

from .runtime_owner import _LOADED_MODEL_RUNTIME, _IreeKernelRuntime


@final
class KernelExecutionOwner:
    """Retain resources per loaded model; scopes select this owner, never a global cache."""

    def __init__(self) -> None:
        self._runtime = _IreeKernelRuntime()
        self._closed = False

    @contextmanager
    def activate(self) -> Iterator[None]:
        """Reuse this model's connection and programs throughout one ordinary operation."""
        if self._closed:
            raise RuntimeError("loaded IREE model execution owner is closed")
        token = _LOADED_MODEL_RUNTIME.set(self._runtime)
        try:
            yield
        finally:
            _LOADED_MODEL_RUNTIME.reset(token)

    def close(self) -> None:
        """Release only this model's prepared programs and runtime connections."""
        if not self._closed:
            self._runtime.close()
            self._closed = True
