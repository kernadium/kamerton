"""Backend-free execution identities shared by forward/backward kernel cache pairs."""

from __future__ import annotations

import re
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from threading import Lock
from typing import ClassVar, Never, Protocol

from kamerton_python_shared.data_type.storage import CacheCustodyOperation, access_single_use_cache

# Provenance contract: PROTOCOL-001/ARCH-001 fix 128 ASCII batch characters and one lowercase
# SHA-256 generation identity. Changing either literal changes the public cache-identity grammar.
_BATCH_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)
_PARAMETER_GENERATION_ID = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


@dataclass(frozen=True, slots=True)
class KernelExecutionScope:
    """One exact input batch and parameter generation bound to retained kernel state."""

    batch_identity: str
    parameter_generation_id: str

    def __post_init__(self) -> None:
        if (
            type(self.batch_identity) is not str
            or _BATCH_IDENTITY.fullmatch(self.batch_identity) is None
        ):
            raise ValueError("batch_identity must be a bounded ASCII identifier")
        if (
            type(self.parameter_generation_id) is not str
            or _PARAMETER_GENERATION_ID.fullmatch(self.parameter_generation_id) is None
        ):
            raise ValueError("parameter_generation_id must be lowercase SHA-256 text")


class _CacheRefusal(Protocol):
    def __call__(self) -> Never: ...


class OneUseCacheCustody[View, Scope](ABC):
    """Own the one-use lifecycle of the kernel caches and the engine's graph cache: bind, validate,
    claim; never native authentication or allocation.

    ``Scope`` is what a caller states about the invocation that made the cache: its execution
    scope, and for the activation caches also the operator authority.
    """

    __slots__ = ("_cache_ref", "_consumed", "_lock")
    _cache_ref: weakref.ReferenceType[object] | None
    _consumed: bool
    _lock: Lock
    _binding_sealed_message: ClassVar[str]
    _stale_cache_failure: ClassVar[_CacheRefusal]

    def __init__(self) -> None:
        self._cache_ref = None
        self._consumed = False
        self._lock = Lock()

    @property
    def _cache(self) -> object | None:
        return None if self._cache_ref is None else self._cache_ref()

    def bind(self, cache: object) -> None:
        if self._cache_ref is not None:
            raise RuntimeError(self._binding_sealed_message)
        # Weak back-reference avoids strong cache <-> binding cycles that pin gigabytes of GPU
        # activations across training steps until cyclic GC triggers.
        self._cache_ref = weakref.ref(cache)

    def validate(self, cache: object, scope: Scope, retained: tuple[View, ...]) -> None:
        access_single_use_cache(
            self,
            lambda: self._matches(cache, scope, retained),
            self._stale_cache_failure,
            CacheCustodyOperation.VALIDATE,
        )

    def claim(self, cache: object, scope: Scope, retained: tuple[View, ...]) -> None:
        access_single_use_cache(
            self,
            lambda: self._matches(cache, scope, retained),
            self._stale_cache_failure,
            CacheCustodyOperation.CLAIM,
        )

    @abstractmethod
    def _matches(self, cache: object, scope: Scope, retained: tuple[View, ...]) -> bool:
        """Authenticate native authority, retained buffers, scope, and mutation versions."""

        raise NotImplementedError
