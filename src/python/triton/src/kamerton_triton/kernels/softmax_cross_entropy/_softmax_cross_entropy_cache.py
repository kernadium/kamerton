"""Opaque one-use cache for Triton softmax-cross-entropy backward."""

from __future__ import annotations

from typing import Never, final

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError

from ..cache import KernelExecutionScope, OneUseCacheCustody
from ..errors import KernelError, KernelErrorCode

_AUTHORITY = object()


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "softmax-cross-entropy backward requires an unconsumed cache from the same "
        "invocation and scope",
    )


@final
class SoftmaxCrossEntropyForwardCache:
    """Exact probabilities and class indices retained for one matching backward."""

    __slots__ = (
        "__weakref__",
        "_binding",
        "_class_index",
        "_logits_dtype",
        "_softmax_probability",
    )
    _binding: _SoftmaxCrossEntropyCacheBinding
    _class_index: TensorView
    _logits_dtype: ElementDataType
    _softmax_probability: TensorView

    def __init__(self) -> None:
        raise TypeError(
            "SoftmaxCrossEntropyForwardCache values are created only by "
            "softmax_cross_entropy_forward"
        )

    @property
    def softmax_probability(self) -> TensorView:
        return self._softmax_probability

    @property
    def class_index(self) -> TensorView:
        return self._class_index

    @property
    def logits_dtype(self) -> ElementDataType:
        return self._logits_dtype


class _SoftmaxCrossEntropyCacheBinding(OneUseCacheCustody[TensorView, KernelExecutionScope]):
    _binding_sealed_message = "softmax-cross-entropy cache binding was already sealed"
    _stale_cache_failure = staticmethod(_raise_stale_cache)

    __slots__ = (
        "_authority",
        "_logits_dtype",
        "_retained",
        "_scope",
        "_versions",
    )

    def __init__(
        self,
        scope: KernelExecutionScope,
        retained: tuple[TensorView, TensorView],
        logits_dtype: ElementDataType,
    ) -> None:
        super().__init__()
        self._authority = _AUTHORITY
        self._logits_dtype = logits_dtype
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
            and type(cache) is SoftmaxCrossEntropyForwardCache
            and cache.logits_dtype is self._logits_dtype
            and self._scope == scope
            and all(
                observed is expected
                for observed, expected in zip(retained, self._retained, strict=True)
            )
            and self._versions == tuple(torch_backend.mutation_version(view) for view in retained)
        )


def create_cache(
    scope: KernelExecutionScope,
    softmax_probability: TensorView,
    class_index: TensorView,
    logits_dtype: ElementDataType,
) -> SoftmaxCrossEntropyForwardCache:
    """Seal exact successful-forward state into one fresh invocation cache."""

    if (
        logits_dtype not in (ElementDataType.FP32, ElementDataType.BF16)
        or softmax_probability.descriptor.element_dtype is not ElementDataType.FP32
    ):
        raise ValueError(
            "softmax cache requires fp32 native statistics and a declared logits dtype"
        )
    cache = object.__new__(SoftmaxCrossEntropyForwardCache)
    retained = (softmax_probability, class_index)
    binding = _SoftmaxCrossEntropyCacheBinding(scope, retained, logits_dtype)
    object.__setattr__(cache, "_binding", binding)
    object.__setattr__(cache, "_softmax_probability", softmax_probability)
    object.__setattr__(cache, "_class_index", class_index)
    object.__setattr__(cache, "_logits_dtype", logits_dtype)
    binding.bind(cache)
    return cache


def require_cache(
    value: object,
    scope: KernelExecutionScope,
) -> SoftmaxCrossEntropyForwardCache:
    """Authenticate one unconsumed matching cache without claiming it."""

    if type(value) is not SoftmaxCrossEntropyForwardCache:
        _raise_stale_cache()
    retained = (value.softmax_probability, value.class_index)
    try:
        value._binding.validate(value, scope, retained)
    except (AttributeError, RuntimeError, TensorViewError, TypeError):
        _raise_stale_cache()
    return value


def require_cache_route(cache: SoftmaxCrossEntropyForwardCache) -> None:
    """Reauthenticate retained bindings before any descriptor-derived reads."""

    try:
        torch_backend.reauthenticate_view(cache.softmax_probability)
        torch_backend.reauthenticate_view(cache.class_index)
    except (TensorViewError, TypeError):
        _raise_stale_cache()


def claim_cache(
    cache: SoftmaxCrossEntropyForwardCache,
    scope: KernelExecutionScope,
) -> None:
    """Atomically consume the validated cache before private execution."""

    retained = (cache.softmax_probability, cache.class_index)
    try:
        cache._binding.claim(cache, scope, retained)
    except (AttributeError, RuntimeError, TensorViewError, TypeError):
        _raise_stale_cache()
