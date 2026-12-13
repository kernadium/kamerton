"""Opaque one-use invocation caches shared by SiLU and SwiGLU."""

from __future__ import annotations

from typing import NamedTuple, Never, final

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewError

from ..cache import KernelExecutionScope, OneUseCacheCustody
from ..errors import KernelError, KernelErrorCode

_SILU_AUTHORITY = object()
_SWIGLU_AUTHORITY = object()


class _OperatorScope(NamedTuple):
    """What a caller states about an activation invocation: the operator's authority with the
    execution scope, so a SiLU cache never passes for a SwiGLU cache."""

    authority: object
    execution_scope: KernelExecutionScope


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "backward requires an unconsumed cache from the same invocation and scope",
    )


@final
class SiluForwardCache:
    """Opaque retained gate projection for exactly one SiLU backward."""

    __slots__ = ("__weakref__", "_binding", "_gate_projection")
    _binding: _ActivationCacheBinding
    _gate_projection: TensorView

    def __init__(self) -> None:
        raise TypeError("SiluForwardCache values are created only by silu_forward")

    @property
    def gate_projection(self) -> TensorView:
        return self._gate_projection


@final
class SwiGluForwardCache:
    """Opaque retained operands for exactly one SwiGLU backward."""

    __slots__ = ("__weakref__", "_binding", "_gate_projection", "_up_projection")
    _binding: _ActivationCacheBinding
    _gate_projection: TensorView
    _up_projection: TensorView

    def __init__(self) -> None:
        raise TypeError("SwiGluForwardCache values are created only by swiglu_forward")

    @property
    def up_projection(self) -> TensorView:
        return self._up_projection

    @property
    def gate_projection(self) -> TensorView:
        return self._gate_projection


class _ActivationCacheBinding(OneUseCacheCustody[TensorView, _OperatorScope]):
    _binding_sealed_message = "activation cache binding was already sealed"
    _stale_cache_failure = staticmethod(_raise_stale_cache)

    __slots__ = ("_authority", "_retained", "_scope", "_versions")

    def __init__(
        self,
        authority: object,
        scope: KernelExecutionScope,
        retained: tuple[TensorView, ...],
    ) -> None:
        super().__init__()
        self._authority = authority
        self._retained = retained
        self._scope = scope
        self._versions = tuple(torch_backend.mutation_version(view) for view in retained)

    def _matches(
        self,
        cache: object,
        scope: _OperatorScope,
        retained: tuple[TensorView, ...],
    ) -> bool:
        return (
            self._authority is scope.authority
            and self._cache is cache
            and self._scope == scope.execution_scope
            and len(retained) == len(self._retained)
            and all(
                observed is expected
                for observed, expected in zip(retained, self._retained, strict=True)
            )
            and self._versions == tuple(torch_backend.mutation_version(view) for view in retained)
        )


def create_silu_cache(
    scope: KernelExecutionScope,
    gate_projection: TensorView,
) -> SiluForwardCache:
    """Seal the exact SiLU input into a fresh invocation binding."""

    cache = object.__new__(SiluForwardCache)
    binding = _ActivationCacheBinding(_SILU_AUTHORITY, scope, (gate_projection,))
    object.__setattr__(cache, "_binding", binding)
    object.__setattr__(cache, "_gate_projection", gate_projection)
    binding.bind(cache)
    return cache


def create_swiglu_cache(
    scope: KernelExecutionScope,
    up_projection: TensorView,
    gate_projection: TensorView,
) -> SwiGluForwardCache:
    """Seal the two exact SwiGLU inputs into a fresh invocation binding."""

    cache = object.__new__(SwiGluForwardCache)
    binding = _ActivationCacheBinding(_SWIGLU_AUTHORITY, scope, (up_projection, gate_projection))
    object.__setattr__(cache, "_binding", binding)
    object.__setattr__(cache, "_up_projection", up_projection)
    object.__setattr__(cache, "_gate_projection", gate_projection)
    binding.bind(cache)
    return cache


def require_silu_cache(value: object, scope: KernelExecutionScope) -> SiluForwardCache:
    """Authenticate an unconsumed SiLU cache without claiming it."""

    if type(value) is not SiluForwardCache:
        _raise_stale_cache()
    retained = (value.gate_projection,)
    try:
        value._binding.validate(value, _OperatorScope(_SILU_AUTHORITY, scope), retained)
    except (AttributeError, RuntimeError, TypeError):
        _raise_stale_cache()
    return value


def require_swiglu_cache(value: object, scope: KernelExecutionScope) -> SwiGluForwardCache:
    """Authenticate an unconsumed SwiGLU cache without claiming it."""

    if type(value) is not SwiGluForwardCache:
        _raise_stale_cache()
    retained = (value.up_projection, value.gate_projection)
    try:
        value._binding.validate(value, _OperatorScope(_SWIGLU_AUTHORITY, scope), retained)
    except (AttributeError, RuntimeError, TypeError):
        _raise_stale_cache()
    return value


def claim_silu_cache(cache: SiluForwardCache, scope: KernelExecutionScope) -> None:
    """Atomically consume one validated SiLU invocation."""

    cache._binding.claim(cache, _OperatorScope(_SILU_AUTHORITY, scope), (cache.gate_projection,))


def claim_swiglu_cache(cache: SwiGluForwardCache, scope: KernelExecutionScope) -> None:
    """Atomically consume one validated SwiGLU invocation."""

    retained = (cache.up_projection, cache.gate_projection)
    cache._binding.claim(cache, _OperatorScope(_SWIGLU_AUTHORITY, scope), retained)


def require_cache_route(retained: tuple[TensorView, ...]) -> None:
    """Reauthenticate every retained descriptor and exact live storage binding."""

    try:
        for view in retained:
            torch_backend.reauthenticate_view(view)
    except (TensorViewError, TypeError):
        _raise_stale_cache()
