"""Opaque one-use cache for Triton mean-squared-error backward."""

from __future__ import annotations

from typing import Never, final

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewError

from ..cache import KernelExecutionScope, OneUseCacheCustody
from ..errors import KernelError, KernelErrorCode

_AUTHORITY = object()


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "mean-squared-error backward requires an unconsumed cache from the same invocation "
        "and scope",
    )


@final
class MeanSquaredErrorForwardCache:
    """Opaque exact prediction and target retained for one matching backward."""

    __slots__ = ("__weakref__", "_binding", "_prediction", "_target")
    _binding: _MeanSquaredErrorCacheBinding
    _prediction: TensorView
    _target: TensorView

    def __init__(self) -> None:
        raise TypeError(
            "MeanSquaredErrorForwardCache values are created only by mean_squared_error_forward"
        )

    @property
    def prediction(self) -> TensorView:
        return self._prediction

    @property
    def target(self) -> TensorView:
        return self._target


class _MeanSquaredErrorCacheBinding(OneUseCacheCustody[TensorView, KernelExecutionScope]):
    _binding_sealed_message = "mean-squared-error cache binding was already sealed"
    _stale_cache_failure = staticmethod(_raise_stale_cache)

    __slots__ = (
        "_authority",
        "_retained",
        "_scope",
        "_versions",
    )

    def __init__(
        self,
        scope: KernelExecutionScope,
        retained: tuple[TensorView, TensorView],
    ) -> None:
        super().__init__()
        self._authority = _AUTHORITY
        self._retained = retained
        self._scope = scope
        self._versions = tuple(torch_backend.mutation_version(view) for view in retained)

    def _matches(
        self,
        cache: object,
        scope: KernelExecutionScope,
        retained: tuple[TensorView, ...],
    ) -> bool:
        return (
            self._authority is _AUTHORITY
            and self._cache is cache
            and self._scope == scope
            and all(
                observed is expected
                for observed, expected in zip(retained, self._retained, strict=True)
            )
            and self._versions == tuple(torch_backend.mutation_version(view) for view in retained)
        )


def create_mean_squared_error_cache(
    scope: KernelExecutionScope,
    prediction: TensorView,
    target: TensorView,
) -> MeanSquaredErrorForwardCache:
    """Seal the exact successful forward operands into a fresh invocation cache."""

    cache = object.__new__(MeanSquaredErrorForwardCache)
    binding = _MeanSquaredErrorCacheBinding(scope, (prediction, target))
    object.__setattr__(cache, "_binding", binding)
    object.__setattr__(cache, "_prediction", prediction)
    object.__setattr__(cache, "_target", target)
    binding.bind(cache)
    return cache


def require_mean_squared_error_cache(
    value: object,
    scope: KernelExecutionScope,
) -> MeanSquaredErrorForwardCache:
    """Authenticate one unconsumed matching cache without claiming it."""

    if type(value) is not MeanSquaredErrorForwardCache:
        _raise_stale_cache()
    retained = (value.prediction, value.target)
    try:
        value._binding.validate(value, scope, retained)
    except (AttributeError, RuntimeError, TensorViewError, TypeError):
        _raise_stale_cache()
    return value


def require_cache_route(cache: MeanSquaredErrorForwardCache) -> None:
    """Reauthenticate retained descriptors and exact live Torch storage bindings."""

    try:
        torch_backend.reauthenticate_view(cache.prediction)
        torch_backend.reauthenticate_view(cache.target)
    except (TensorViewError, TypeError):
        _raise_stale_cache()


def claim_mean_squared_error_cache(
    cache: MeanSquaredErrorForwardCache,
    scope: KernelExecutionScope,
) -> None:
    """Atomically consume the validated cache before private execution begins."""

    try:
        cache._binding.claim(cache, scope, (cache.prediction, cache.target))
    except (AttributeError, RuntimeError, TensorViewError, TypeError):
        _raise_stale_cache()
