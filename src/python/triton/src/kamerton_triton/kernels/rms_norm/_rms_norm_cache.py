"""Opaque invocation-, scope-, mutation-, and lifecycle-bound RMSNorm caches."""

from __future__ import annotations

from typing import Never, final

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError

from ..cache import KernelExecutionScope, OneUseCacheCustody
from ..errors import KernelError, KernelErrorCode
from . import _rms_norm_support as support

_CACHE_AUTHORITY = object()


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "RMSNorm backward requires an unconsumed cache from the same invocation and scope",
    )


@final
class RmsNormForwardCache:
    """Opaque matching forward state required by reverse evaluation."""

    __slots__ = (
        "__weakref__",
        "_binding",
        "_inverse_root_mean_square",
        "_mean_square",
        "_normalization_scale",
        "_residual_stream",
    )
    _binding: _RmsNormCacheBinding
    _inverse_root_mean_square: TensorView
    _mean_square: TensorView
    _normalization_scale: TensorView
    _residual_stream: TensorView

    def __init__(self) -> None:
        raise TypeError("RmsNormForwardCache values are created only by rms_norm_forward")

    @property
    def residual_stream(self) -> TensorView:
        return self._residual_stream

    @property
    def normalization_scale(self) -> TensorView:
        return self._normalization_scale

    @property
    def mean_square(self) -> TensorView:
        return self._mean_square

    @property
    def inverse_root_mean_square(self) -> TensorView:
        return self._inverse_root_mean_square


class _RmsNormCacheBinding(OneUseCacheCustody[TensorView, KernelExecutionScope]):
    _binding_sealed_message = "RMSNorm cache binding was already sealed"
    _stale_cache_failure = staticmethod(_raise_stale_cache)

    __slots__ = ("_authority", "_inverse", "_mean", "_residual", "_scale", "_scope", "_versions")

    def __init__(
        self,
        scope: KernelExecutionScope,
        residual: TensorView,
        scale: TensorView,
        mean: TensorView,
        inverse: TensorView,
    ) -> None:
        super().__init__()
        self._authority = _CACHE_AUTHORITY
        self._inverse = inverse
        self._mean = mean
        self._residual = residual
        self._scale = scale
        self._scope = scope
        self._versions = tuple(
            torch_backend.mutation_version(view) for view in (residual, scale, mean, inverse)
        )

    def _matches(
        self,
        cache: object,
        scope: KernelExecutionScope,
        retained: tuple[TensorView, ...],
    ) -> bool:
        return (
            self._authority is _CACHE_AUTHORITY
            and self._cache is cache
            and self._scope == scope
            and all(
                observed is expected
                for observed, expected in zip(
                    retained,
                    (self._residual, self._scale, self._mean, self._inverse),
                    strict=True,
                )
            )
            and self._versions == tuple(torch_backend.mutation_version(view) for view in retained)
        )


def create_cache(
    scope: KernelExecutionScope,
    residual: TensorView,
    scale: TensorView,
    mean: TensorView,
    inverse: TensorView,
) -> RmsNormForwardCache:
    """Seal exact retained views into a fresh unforgeable invocation binding."""

    cache = object.__new__(RmsNormForwardCache)
    binding = _RmsNormCacheBinding(scope, residual, scale, mean, inverse)
    object.__setattr__(cache, "_binding", binding)
    object.__setattr__(cache, "_residual_stream", residual)
    object.__setattr__(cache, "_normalization_scale", scale)
    object.__setattr__(cache, "_mean_square", mean)
    object.__setattr__(cache, "_inverse_root_mean_square", inverse)
    binding.bind(cache)
    return cache


def require_matching_cache(
    value: object,
    scope: KernelExecutionScope,
) -> RmsNormForwardCache:
    """Authenticate one unconsumed cache without claiming a failed validation attempt."""

    if type(value) is not RmsNormForwardCache:
        _raise_stale_cache()
    try:
        value._binding.validate(value, scope, _retained_views(value))
    except (AttributeError, RuntimeError, TypeError):
        _raise_stale_cache()
    return value


def claim_matching_cache(cache: RmsNormForwardCache, scope: KernelExecutionScope) -> None:
    """Atomically consume one cache after all caller-controlled validation succeeds."""

    cache._binding.claim(cache, scope, _retained_views(cache))


def _retained_views(cache: RmsNormForwardCache) -> tuple[TensorView, ...]:
    """The four views a cache retains, in the order its binding recorded them."""

    return (
        cache.residual_stream,
        cache.normalization_scale,
        cache.mean_square,
        cache.inverse_root_mean_square,
    )


def require_cache_route(cache: RmsNormForwardCache) -> None:
    """Reauthenticate retained descriptors, devices, dtypes, and storage epochs."""

    batch_size = cache.residual_stream.descriptor.shape_dimensions[0]
    for statistic in (cache.mean_square, cache.inverse_root_mean_square):
        if statistic.descriptor.rank != 1 or statistic.descriptor.shape_dimensions != (batch_size,):
            _raise_stale_cache()
        if statistic.descriptor.element_dtype is not ElementDataType.FP32:
            _raise_stale_cache()
    support.require_device_route((cache.mean_square, cache.inverse_root_mean_square))
    if not torch_backend.same_device(cache.residual_stream, cache.inverse_root_mean_square):
        raise KernelError(KernelErrorCode.DEVICE_MISMATCH, "RMSNorm cache changed device")
    try:
        for retained_view in _retained_views(cache):
            torch_backend.reauthenticate_view(retained_view)
    except (TensorViewError, TypeError):
        _raise_stale_cache()
