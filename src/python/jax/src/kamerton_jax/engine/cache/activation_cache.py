"""Generation-, batch-, and one-use-bound JAX graph activation cache."""

from __future__ import annotations

import re
import threading
import weakref
from typing import Never, final

from kamerton_python_shared.data_type.storage import (
    CacheCustodyOperation,
    GraphViewAdmission,
    access_single_use_cache,
    identical_view_owners,
)
from kamerton_python_shared.graph.records import ActivationCacheFields

from kamerton_jax.configuration import ModelConfiguration, WorkloadConfiguration
from kamerton_jax.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewDescriptor,
)
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ..parameters.parameter_registry import ParameterRegistry
from ._activation_cache_binding import _GraphCacheScope
from ._activation_cache_records import (
    ActivationCacheCandidate,
    ActivationCacheEntry,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
)

_STORAGE_OPERATIONS = tensor_storage_operations()

__all__ = (
    "ActivationCacheCandidate",
    "ActivationCacheEntry",
    "BlockActivationCacheEntry",
    "FinalNormalizationCacheEntry",
)

_BATCH_IDENTITY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z", flags=re.ASCII)
_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


class ActivationCacheAuthenticationError(ValueError):
    """A private graph-cache candidate failed complete publication validation."""


def require_batch_identity(batch_identity: str) -> str:
    """Validate the bounded GRAPH invocation identity shared by forward and cache."""

    if type(batch_identity) is not str or _BATCH_IDENTITY.fullmatch(batch_identity) is None:
        raise ValueError("batch identity must be bounded canonical ASCII")
    return batch_identity


@final
class ActivationCache(
    ActivationCacheFields[TensorView, BlockActivationCacheEntry, FinalNormalizationCacheEntry]
):
    """Opaque immutable authority for exactly one matching graph backward operation."""

    __slots__ = (
        "__weakref__",
        "_batch_identity",
        "_binding",
        "_blocks",
        "_configuration_sha256",
        "_final_normalization",
        "_input_tensor",
        "_output",
        "_parameter_generation_id",
    )
    _batch_identity: str
    _binding: _GraphCacheBinding
    _blocks: tuple[BlockActivationCacheEntry, ...]
    _configuration_sha256: str
    _final_normalization: FinalNormalizationCacheEntry
    _input_tensor: TensorView
    _output: TensorView
    _parameter_generation_id: str

    def __init__(self) -> None:
        raise TypeError("ActivationCache values are created only by engine.forward")

    @property
    def parameter_generation_id(self) -> str:
        return self._parameter_generation_id

    @property
    def batch_identity(self) -> str:
        return self._batch_identity


class _GraphCacheBinding:
    __slots__ = (
        "_cache",
        "_consumed",
        "_descriptors",
        "_lock",
        "_retained",
        "_scope",
    )

    def __init__(
        self,
        cache: ActivationCache,
        scope: _GraphCacheScope,
        retained: tuple[TensorView, ...],
    ) -> None:
        # Weak back-reference avoids a strong cycle (cache -> _binding -> cache) that would pin
        # gigabytes of forward activations and previous-step parameters until cyclic GC runs.
        self._cache: weakref.ReferenceType[ActivationCache] = weakref.ref(cache)
        self._scope = scope
        self._consumed = False
        self._lock = threading.Lock()
        self._retained = retained
        self._descriptors = _authenticated_descriptors(retained)

    def validate(
        self,
        cache: ActivationCache,
        configuration_sha256: str,
        parameter_registry: ParameterRegistry,
        batch_identity: str,
    ) -> None:
        access_single_use_cache(
            self,
            lambda: self._matches(cache, configuration_sha256, parameter_registry, batch_identity),
            _raise_stale_cache,
            CacheCustodyOperation.VALIDATE,
        )

    def claim(
        self,
        cache: ActivationCache,
        configuration_sha256: str,
        parameter_registry: ParameterRegistry,
        batch_identity: str,
    ) -> None:
        access_single_use_cache(
            self,
            lambda: self._matches(cache, configuration_sha256, parameter_registry, batch_identity),
            _raise_stale_cache,
            CacheCustodyOperation.CLAIM,
        )

    def _matches(
        self,
        cache: ActivationCache,
        configuration_sha256: str,
        parameter_registry: ParameterRegistry,
        batch_identity: str,
    ) -> bool:
        retained = _retained_views(cache)
        scope = self._scope
        return (
            self._cache() is cache
            and scope.matches(configuration_sha256, parameter_registry, batch_identity)
            and cache._configuration_sha256 == configuration_sha256
            and cache._parameter_generation_id == scope.parameter_generation_id
            and cache._batch_identity == batch_identity
            and identical_view_owners(retained, self._retained)
            and self._descriptors == _authenticated_descriptors(retained)
        )


def _authenticated_descriptors(
    views: tuple[TensorView, ...],
) -> tuple[TensorViewDescriptor, ...]:
    for view in views:
        _STORAGE_OPERATIONS.reauthenticate_view(view)
    return tuple(view.descriptor for view in views)


def _require_view(
    view: TensorView,
    shape: tuple[int, ...],
    element_dtype: ElementDataType,
    role: str,
) -> None:
    GraphViewAdmission(
        TensorView,
        _STORAGE_OPERATIONS.reauthenticate_view,
        _STORAGE_OPERATIONS.is_route_device,
        ActivationCacheAuthenticationError,
    ).require(view, shape, element_dtype, TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR, role)


def _validate_block(
    block: BlockActivationCacheEntry,
    block_number: int,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute_dtype: ElementDataType,
) -> tuple[TensorView, ...]:
    if type(block) is not BlockActivationCacheEntry or block.block_number != block_number:
        raise ActivationCacheAuthenticationError("activation-cache block order is invalid")
    model_shape = (workload.batch_size, model.model_width)
    intermediate_shape = (workload.batch_size, model.intermediate_width)
    for role, view, shape, element_dtype in (
        ("block residual stream", block.residual_stream, model_shape, compute_dtype),
        ("block RMS mean", block.mean_square, (workload.batch_size,), ElementDataType.FP32),
        (
            "block RMS inverse",
            block.inverse_root_mean_square,
            (workload.batch_size,),
            ElementDataType.FP32,
        ),
        ("block normalized", block.normalized, model_shape, compute_dtype),
        ("block up projection", block.up_projection, intermediate_shape, compute_dtype),
        ("block gate projection", block.gate_projection, intermediate_shape, compute_dtype),
        ("block gated activation", block.gated_activation, intermediate_shape, compute_dtype),
        ("block next residual", block.next_residual_stream, model_shape, compute_dtype),
    ):
        _require_view(view, shape, element_dtype, role)
    return (
        block.mean_square,
        block.inverse_root_mean_square,
        block.normalized,
        block.up_projection,
        block.gate_projection,
        block.gated_activation,
        block.next_residual_stream,
    )


def _require_candidate_structure(
    candidate: ActivationCacheCandidate,
) -> tuple[ModelConfiguration, tuple[BlockActivationCacheEntry, ...], FinalNormalizationCacheEntry]:
    if type(candidate) is not ActivationCacheCandidate:
        raise ActivationCacheAuthenticationError("activation-cache candidate type is invalid")
    model = candidate.model
    blocks = candidate.blocks
    final = candidate.final_normalization
    if (
        type(model) is not ModelConfiguration
        or type(candidate.workload) is not WorkloadConfiguration
        or type(blocks) is not tuple
        or len(blocks) != model.block_count
        or type(final) is not FinalNormalizationCacheEntry
        or _LOWER_SHA256.fullmatch(candidate.configuration_sha256) is None
        or _LOWER_SHA256.fullmatch(candidate.parameter_generation_id) is None
    ):
        raise ActivationCacheAuthenticationError("activation-cache structure is incomplete")
    try:
        require_batch_identity(candidate.batch_identity)
    except ValueError as error:
        raise ActivationCacheAuthenticationError(
            "activation-cache batch identity is invalid"
        ) from error
    return model, blocks, final


def _validate_cache_candidate(candidate: ActivationCacheCandidate) -> None:
    model, blocks, final = _require_candidate_structure(candidate)
    workload = candidate.workload
    if type(candidate.input_tensor) is not TensorView:
        raise ActivationCacheAuthenticationError("compute input is not an exact TensorView")
    compute_dtype = candidate.input_tensor.descriptor.element_dtype
    if compute_dtype not in (ElementDataType.BF16, ElementDataType.FP32):
        raise ActivationCacheAuthenticationError("compute input dtype is outside the graph route")
    _require_view(
        candidate.input_tensor,
        (workload.batch_size, model.input_width),
        compute_dtype,
        "compute input",
    )
    _require_view(
        candidate.output,
        (workload.batch_size, model.output_width),
        compute_dtype,
        "graph output",
    )
    produced = [candidate.input_tensor]
    previous_residual: TensorView | None = None
    for block_number, block in enumerate(blocks):
        block_outputs = _validate_block(block, block_number, model, workload, compute_dtype)
        if previous_residual is not None and block.residual_stream is not previous_residual:
            raise ActivationCacheAuthenticationError("residual block chain is discontinuous")
        if previous_residual is None:
            produced.append(block.residual_stream)
        produced.extend(block_outputs)
        previous_residual = block.next_residual_stream
    model_shape = (workload.batch_size, model.model_width)
    for role, view, shape, element_dtype in (
        ("final residual", final.residual_stream, model_shape, compute_dtype),
        ("final RMS mean", final.mean_square, (workload.batch_size,), ElementDataType.FP32),
        (
            "final RMS inverse",
            final.inverse_root_mean_square,
            (workload.batch_size,),
            ElementDataType.FP32,
        ),
        ("final normalized", final.normalized, model_shape, compute_dtype),
    ):
        _require_view(view, shape, element_dtype, role)
    if final.residual_stream is not previous_residual:
        raise ActivationCacheAuthenticationError("final normalization breaks the residual chain")
    produced.extend(
        (final.mean_square, final.inverse_root_mean_square, final.normalized, candidate.output)
    )
    identities = [view.descriptor.storage_identity for view in produced]
    if len(set(identities)) != len(identities):
        raise ActivationCacheAuthenticationError("graph outputs do not own fresh storage")
    if any(
        not _STORAGE_OPERATIONS.same_device(candidate.input_tensor, view) for view in produced[1:]
    ):
        raise ActivationCacheAuthenticationError("graph cache spans multiple devices")


def _retained_views(activation_cache: ActivationCache) -> tuple[TensorView, ...]:
    retained = [activation_cache.input_tensor, activation_cache.output]
    for block in activation_cache.blocks:
        retained.extend(
            (
                block.residual_stream,
                block.mean_square,
                block.inverse_root_mean_square,
                block.normalized,
                block.up_projection,
                block.gate_projection,
                block.gated_activation,
                block.next_residual_stream,
            )
        )
    final = activation_cache.final_normalization
    retained.extend(
        (
            final.residual_stream,
            final.mean_square,
            final.inverse_root_mean_square,
            final.normalized,
        )
    )
    return tuple(retained)


def create_activation_cache(
    candidate: ActivationCacheCandidate,
    parameter_registry: ParameterRegistry,
    parameter_views: tuple[TensorView, ...],
) -> ActivationCache:
    """Validate and atomically seal one complete private graph-cache candidate."""

    try:
        _validate_cache_candidate(candidate)
        scope = _GraphCacheScope.create(
            candidate.configuration_sha256,
            candidate.parameter_generation_id,
            candidate.batch_identity,
            parameter_registry,
            parameter_views,
        )
        activation_cache = object.__new__(ActivationCache)
        for name, value in (
            ("_configuration_sha256", candidate.configuration_sha256),
            ("_parameter_generation_id", candidate.parameter_generation_id),
            ("_batch_identity", candidate.batch_identity),
            ("_input_tensor", candidate.input_tensor),
            ("_output", candidate.output),
            ("_blocks", candidate.blocks),
            ("_final_normalization", candidate.final_normalization),
        ):
            object.__setattr__(activation_cache, name, value)
        binding = _GraphCacheBinding(
            activation_cache,
            scope,
            _retained_views(activation_cache),
        )
        object.__setattr__(activation_cache, "_binding", binding)
        return activation_cache
    except ActivationCacheAuthenticationError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError) as error:
        raise ActivationCacheAuthenticationError(
            "complete activation-cache publication authentication failed"
        ) from error


def require_activation_cache(
    activation_cache: ActivationCache,
    configuration_sha256: str,
    parameter_registry: ParameterRegistry,
    batch_identity: str,
) -> ActivationCache:
    """Authenticate an unconsumed matching graph cache without claiming it."""

    if type(activation_cache) is not ActivationCache:
        _raise_stale_cache()
    try:
        activation_cache._binding.validate(
            activation_cache,
            configuration_sha256,
            parameter_registry,
            batch_identity,
        )
    except AttributeError, RuntimeError, TypeError, ValueError:
        _raise_stale_cache()
    return activation_cache


def claim_activation_cache(
    activation_cache: ActivationCache,
    configuration_sha256: str,
    parameter_registry: ParameterRegistry,
    batch_identity: str,
) -> None:
    """Atomically consume a matching graph cache after backward publication succeeds."""

    activation_cache._binding.claim(
        activation_cache,
        configuration_sha256,
        parameter_registry,
        batch_identity,
    )


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "backward requires one unconsumed matching graph activation cache",
    )
