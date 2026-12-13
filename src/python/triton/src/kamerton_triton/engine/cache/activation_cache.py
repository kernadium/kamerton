"""Generation-, batch-, mutation-, and one-use-bound graph activation cache."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Never, final

from kamerton_python_shared.data_type.storage import GraphViewAdmission
from kamerton_python_shared.graph.records import ActivationCacheFields

from kamerton_triton.configuration import AdmittedConfiguration, ModelConfiguration
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.kernels import (
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    RmsNormForwardCache,
    SwiGluForwardCache,
)
from kamerton_triton.kernels.activation._activation_cache import (
    require_swiglu_cache,
)
from kamerton_triton.kernels.rms_norm._rms_norm_cache import require_matching_cache

from .._execution_route import compute_element_dtype
from .._owned_tensor import EngineDeviceOperations
from ..parameters._compute_parameters import ComputeParameterRegistry
from ..parameters.parameter_registry import ParameterRegistry
from ._activation_cache_binding import _GraphCacheBinding, _GraphCacheScope


class ActivationCacheAuthenticationError(ValueError):
    """A private graph-cache candidate failed complete publication validation."""


@final
@dataclass(frozen=True, slots=True)
class BlockActivationCacheEntry:
    """Ordered retained operator state for one GRAPH-001 residual block."""

    block_number: int
    normalization: RmsNormForwardCache
    normalized: TensorView
    up_projection: TensorView
    swiglu: SwiGluForwardCache
    gated_activation: TensorView
    next_residual_stream: TensorView

    @property
    def residual_stream(self) -> TensorView:
        return self.normalization.residual_stream

    @property
    def normalization_scale(self) -> TensorView:
        return self.normalization.normalization_scale

    @property
    def gate_projection(self) -> TensorView:
        return self.swiglu.gate_projection


@final
@dataclass(frozen=True, slots=True)
class FinalNormalizationCacheEntry:
    """Retained final RMSNorm state and the output-head input."""

    normalization: RmsNormForwardCache
    normalized: TensorView


type ActivationCacheEntry = BlockActivationCacheEntry | FinalNormalizationCacheEntry


@dataclass(frozen=True, slots=True)
class ActivationCacheCandidate:
    """Complete unpublished state assembled by one graph forward invocation."""

    configuration_sha256: str
    configuration: AdmittedConfiguration
    scope: KernelExecutionScope
    input_tensor: TensorView
    output: TensorView
    blocks: tuple[BlockActivationCacheEntry, ...]
    final_normalization: FinalNormalizationCacheEntry
    compute_parameters: ComputeParameterRegistry


@final
class ActivationCache(
    ActivationCacheFields[TensorView, BlockActivationCacheEntry, FinalNormalizationCacheEntry]
):
    """Opaque immutable authority for exactly one matching graph backward operation."""

    __slots__ = (
        "__weakref__",
        "_binding",
        "_blocks",
        "_compute_parameters",
        "_configuration_sha256",
        "_final_normalization",
        "_input_tensor",
        "_output",
        "_scope",
    )
    _binding: _GraphCacheBinding
    _blocks: tuple[BlockActivationCacheEntry, ...]
    _configuration_sha256: str
    _compute_parameters: ComputeParameterRegistry
    _final_normalization: FinalNormalizationCacheEntry
    _input_tensor: TensorView
    _output: TensorView
    _scope: KernelExecutionScope

    def __init__(self) -> None:
        raise TypeError("ActivationCache values are created only by engine.forward")

    @property
    def parameter_generation_id(self) -> str:
        return self._scope.parameter_generation_id

    @property
    def batch_identity(self) -> str:
        return self._scope.batch_identity

    @property
    def compute_parameters(self) -> ComputeParameterRegistry:
        return self._compute_parameters


def _require_view(
    operations: EngineDeviceOperations,
    view: TensorView,
    shape: tuple[int, ...],
    role: str,
    dtype: ElementDataType,
) -> None:
    GraphViewAdmission(
        TensorView,
        operations.reauthenticate_view,
        lambda value: (
            not operations.requires_grad(value) and operations.has_executable_gpu_device(value)
        ),
        ActivationCacheAuthenticationError,
    ).require(view, shape, dtype, TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR, role)


def _validate_block(
    block: BlockActivationCacheEntry,
    block_number: int,
    configuration: AdmittedConfiguration,
    scope: KernelExecutionScope,
    operations: EngineDeviceOperations,
) -> tuple[TensorView, ...]:
    require_view = partial(_require_view, operations)
    model = configuration.model_configuration
    workload = configuration.require_workload()
    dtype = compute_element_dtype(configuration)
    if type(block) is not BlockActivationCacheEntry or block.block_number != block_number:
        raise ActivationCacheAuthenticationError("activation-cache block order is invalid")
    require_matching_cache(block.normalization, scope)
    require_swiglu_cache(block.swiglu, scope)
    model_shape = (workload.batch_size, model.model_width)
    intermediate_shape = (workload.batch_size, model.intermediate_width)
    require_view(block.residual_stream, model_shape, "block residual stream", dtype)
    require_view(block.normalization_scale, (model.model_width,), "block RMS scale", dtype)
    require_view(
        block.normalization.mean_square,
        (workload.batch_size,),
        "block RMS mean",
        ElementDataType.FP32,
    )
    require_view(
        block.normalization.inverse_root_mean_square,
        (workload.batch_size,),
        "block RMS inverse",
        ElementDataType.FP32,
    )
    for role, view in (
        ("block normalized", block.normalized),
        ("block next residual", block.next_residual_stream),
    ):
        require_view(view, model_shape, role, dtype)
    for role, view in (
        ("block up projection", block.up_projection),
        ("block gate projection", block.gate_projection),
        ("block gated activation", block.gated_activation),
    ):
        require_view(view, intermediate_shape, role, dtype)
    if block.swiglu.up_projection is not block.up_projection:
        raise ActivationCacheAuthenticationError("activation leaf caches disagree with graph state")
    return (
        block.normalization.mean_square,
        block.normalization.inverse_root_mean_square,
        block.normalized,
        block.up_projection,
        block.gate_projection,
        block.gated_activation,
        block.next_residual_stream,
    )


def _validate_cache_candidate(
    candidate: ActivationCacheCandidate,
) -> None:
    model = candidate.configuration.model_configuration
    workload = candidate.configuration.require_workload()
    scope = candidate.scope
    input_tensor = candidate.input_tensor
    output = candidate.output
    blocks = candidate.blocks
    final_normalization = candidate.final_normalization
    dtype = compute_element_dtype(candidate.configuration)
    if (
        type(candidate) is not ActivationCacheCandidate
        or type(model) is not ModelConfiguration
        or type(scope) is not KernelExecutionScope
        or type(blocks) is not tuple
        or len(blocks) != model.block_count
        or type(final_normalization) is not FinalNormalizationCacheEntry
        or type(candidate.compute_parameters) is not ComputeParameterRegistry
        or candidate.compute_parameters.dtype is not dtype
    ):
        raise ActivationCacheAuthenticationError("activation-cache structure is incomplete")
    compute_views = candidate.compute_parameters.authenticate()
    operations = candidate.compute_parameters.master.device_operations
    require_view = partial(_require_view, operations)
    require_view(input_tensor, (workload.batch_size, model.input_width), "compute input", dtype)
    require_view(output, (workload.batch_size, model.output_width), "graph output", dtype)
    produced = [input_tensor]
    if dtype is ElementDataType.BF16:
        produced.extend(compute_views)
    previous_residual: TensorView | None = None
    for block_number, block in enumerate(blocks):
        block_outputs = _validate_block(
            block, block_number, candidate.configuration, scope, operations
        )
        if previous_residual is not None and block.residual_stream is not previous_residual:
            raise ActivationCacheAuthenticationError("residual block chain is discontinuous")
        if previous_residual is None:
            produced.append(block.residual_stream)
        produced.extend(block_outputs)
        previous_residual = block.next_residual_stream
    require_matching_cache(final_normalization.normalization, scope)
    model_shape = (workload.batch_size, model.model_width)
    require_view(
        final_normalization.normalization.residual_stream, model_shape, "final residual", dtype
    )
    require_view(
        final_normalization.normalization.normalization_scale,
        (model.model_width,),
        "final RMS scale",
        dtype,
    )
    for role, view in (
        ("final RMS mean", final_normalization.normalization.mean_square),
        ("final RMS inverse", final_normalization.normalization.inverse_root_mean_square),
    ):
        require_view(view, (workload.batch_size,), role, ElementDataType.FP32)
    require_view(final_normalization.normalized, model_shape, "final normalized", dtype)
    if final_normalization.normalization.residual_stream is not previous_residual:
        raise ActivationCacheAuthenticationError("final normalization breaks the residual chain")
    produced.extend(
        (
            final_normalization.normalization.mean_square,
            final_normalization.normalization.inverse_root_mean_square,
            final_normalization.normalized,
            output,
        )
    )
    identities = [view.descriptor.storage_identity for view in produced]
    if len(set(identities)) != len(identities):
        raise ActivationCacheAuthenticationError("graph outputs do not own fresh storage")
    if any(not operations.same_device(input_tensor, view) for view in produced[1:]):
        raise ActivationCacheAuthenticationError("graph cache spans multiple devices")


def _retained_views(cache: ActivationCache) -> tuple[TensorView, ...]:
    retained = [cache.input_tensor, cache.output, *cache.compute_parameters.authenticate()]
    for block in cache.blocks:
        retained.extend(
            (
                block.residual_stream,
                block.normalization_scale,
                block.normalization.mean_square,
                block.normalization.inverse_root_mean_square,
                block.normalized,
                block.up_projection,
                block.gate_projection,
                block.gated_activation,
                block.next_residual_stream,
            )
        )
    final = cache.final_normalization
    retained.extend(
        (
            final.normalization.residual_stream,
            final.normalization.normalization_scale,
            final.normalization.mean_square,
            final.normalization.inverse_root_mean_square,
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
        if candidate.compute_parameters.master is not parameter_registry:
            raise ActivationCacheAuthenticationError("compute parameters have a foreign master")
        _validate_cache_candidate(candidate)
        scope = _GraphCacheScope.create(
            candidate.configuration_sha256,
            candidate.scope,
            parameter_registry,
            parameter_views,
        )
        cache = object.__new__(ActivationCache)
        object.__setattr__(cache, "_configuration_sha256", candidate.configuration_sha256)
        object.__setattr__(cache, "_scope", candidate.scope)
        object.__setattr__(cache, "_input_tensor", candidate.input_tensor)
        object.__setattr__(cache, "_output", candidate.output)
        object.__setattr__(cache, "_blocks", candidate.blocks)
        object.__setattr__(cache, "_final_normalization", candidate.final_normalization)
        object.__setattr__(cache, "_compute_parameters", candidate.compute_parameters)
        binding = _GraphCacheBinding(
            cache,
            scope,
            _retained_views(cache),
        )
        object.__setattr__(cache, "_binding", binding)
        return cache
    except ActivationCacheAuthenticationError:
        raise
    except (AttributeError, KernelError, RuntimeError, TypeError, ValueError) as error:
        raise ActivationCacheAuthenticationError(
            "complete activation-cache publication authentication failed"
        ) from error


def require_activation_cache(
    cache: ActivationCache,
    configuration_sha256: str,
    scope: KernelExecutionScope,
    parameter_registry: ParameterRegistry,
) -> ActivationCache:
    """Authenticate an unconsumed matching graph cache without claiming it."""

    if type(cache) is not ActivationCache:
        _raise_stale_cache()
    try:
        if (
            cache._configuration_sha256 != configuration_sha256
            or cache._scope != scope
            or cache.compute_parameters.master is not parameter_registry
        ):
            _raise_stale_cache()
        cache._binding.validate(
            cache,
            (configuration_sha256, scope, parameter_registry),
            _retained_views(cache),
        )
    except KernelError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        _raise_stale_cache()
    return cache


def claim_activation_cache(
    cache: ActivationCache,
    configuration_sha256: str,
    scope: KernelExecutionScope,
    parameter_registry: ParameterRegistry,
) -> None:
    """Atomically consume a matching graph cache after backward validation succeeds."""

    if type(cache) is not ActivationCache:
        _raise_stale_cache()
    try:
        if (
            cache._configuration_sha256 != configuration_sha256
            or cache._scope != scope
            or cache.compute_parameters.master is not parameter_registry
        ):
            _raise_stale_cache()
        cache._binding.claim(
            cache,
            (configuration_sha256, scope, parameter_registry),
            _retained_views(cache),
        )
    except KernelError:
        raise
    except (AttributeError, RuntimeError, TypeError, ValueError):
        _raise_stale_cache()


def _raise_stale_cache() -> Never:
    raise KernelError(
        KernelErrorCode.STALE_OR_MISSING_CACHE,
        "backward requires one unconsumed matching graph activation cache",
    )
