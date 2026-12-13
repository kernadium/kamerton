"""Explicit model-owned programs and the original bounded standalone shape-only cache."""

from collections.abc import Callable
from functools import lru_cache
from threading import RLock
from types import TracebackType
from typing import cast, final
from weakref import WeakKeyDictionary, ref


@final
class ProgramOwner:
    """Retain prepared functions until this loaded model is explicitly closed."""

    def __init__(self) -> None:
        self._releases: list[Callable[[], None]] = []
        self._lock = RLock()
        self._closed = False

    def require_open(self) -> None:
        """A caller passes ownership explicitly; no ambient execution context exists."""
        if self._closed:
            raise RuntimeError("loaded JAX model program owner is closed")

    def retain(self, release: Callable[[], None]) -> None:
        with self._lock:
            self.require_open()
            self._releases.append(release)

    def __enter__(self) -> ProgramOwner:
        self.require_open()
        return self

    def __exit__(
        self,
        _error_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            for release in self._releases:
                release()
            self._releases.clear()
            self._closed = True


class OwnedProgramFactory[**Parameters, Result]:
    """A typed cache per explicit model, with the original 32-shape standalone behavior."""

    def __init__(self, factory: Callable[Parameters, Result]) -> None:
        self._factory = factory
        self._standalone = lru_cache(maxsize=32)(factory)
        self._owned: WeakKeyDictionary[
            ProgramOwner, tuple[Callable[Parameters, Result], Callable[[], None]]
        ] = WeakKeyDictionary()

    def __call__(self, *arguments: Parameters.args, **keywords: Parameters.kwargs) -> Result:
        return cast(Callable[Parameters, Result], self._standalone)(*arguments, **keywords)

    def for_owner(self, owner: ProgramOwner | None) -> Callable[Parameters, Result]:
        """Bind this exact factory to the requested model, without erased program values."""
        if owner is None:
            return cast(Callable[Parameters, Result], self._standalone)
        owner.require_open()
        if owner not in self._owned:
            cached = lru_cache(maxsize=32)(self._factory)
            prepared = cast(Callable[Parameters, Result], cached)
            owner_reference = ref(owner)

            def invoke(*arguments: Parameters.args, **keywords: Parameters.kwargs) -> Result:
                selected = owner_reference()
                if selected is None:
                    raise RuntimeError("loaded JAX model program owner was released")
                selected.require_open()
                return prepared(*arguments, **keywords)

            owner.retain(cached.cache_clear)
            self._owned[owner] = (invoke, cached.cache_clear)
        return self._owned[owner][0]

    def cache_clear(self) -> None:
        """Preserve the original test reset seam for this factory's pure compiled code."""
        self._standalone.cache_clear()
        for _programs, release in tuple(self._owned.values()):
            release()


def owned_program[**Parameters, Result](
    factory: Callable[Parameters, Result],
) -> OwnedProgramFactory[Parameters, Result]:
    return OwnedProgramFactory(factory)
