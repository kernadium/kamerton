"""One compiled FP32/BF16 forward route and retained-cache adapter for python_jax."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, cast

import jax

from kamerton_jax.configuration import ModelConfiguration
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
)
from kamerton_jax.kernels import KernelError, KernelErrorCode
from kamerton_jax.kernels.compilation_port import compile_program
from kamerton_jax.kernels.storage_port import tensor_storage_operations

from ._differentiable_graph import (
    BlockForwardArrays,
    GraphForwardArrays,
    ParameterArrays,
    complete_graph_forward,
)
from ._finite_status import require_finite_status
from ._graph_numeric_route import GraphNumericRoute
from .cache._activation_cache_records import (
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
)
from .cache.activation_cache import ActivationCache
from .program_owner import ProgramOwner, owned_program

_STORAGE_OPERATIONS = tensor_storage_operations()
# Padded BF16 matrix products enforce M, N, K >= 16, so (M + N) * K >= 512 > 100.
# Pin the XLA threshold so an ambient compiler setting cannot move BF16 dots below
# the GEMM-rewrite boundary.
_XLA_GPU_GEMM_REWRITE_SIZE_THRESHOLD = 100
_BFLOAT16_COMPILER_OPTIONS: dict[str, int] = {
    "xla_gpu_gemm_rewrite_size_threshold": _XLA_GPU_GEMM_REWRITE_SIZE_THRESHOLD,
}


class _ForwardFunction(Protocol):
    def __call__(
        self,
        parameters: ParameterArrays,
        input_tensor: jax.Array,
    ) -> GraphForwardArrays: ...

    def lower(
        self,
        parameters: ParameterArrays,
        input_tensor: jax.Array,
    ) -> jax.stages.Lowered: ...


@dataclass(frozen=True, slots=True)
class ComposedForwardExecution:
    """Retained values from one compiled graph, including a captured autodiff primal."""

    output: TensorView
    blocks: tuple[BlockActivationCacheEntry, ...]
    final_normalization: FinalNormalizationCacheEntry


@owned_program
def _compiled_graph_forward(
    model: ModelConfiguration,
    compute_dtype: ElementDataType,
) -> _ForwardFunction:
    route = GraphNumericRoute(compute_dtype)

    def execute(parameters: ParameterArrays, input_tensor: jax.Array) -> GraphForwardArrays:
        return complete_graph_forward(model, route, parameters, input_tensor)

    options = _BFLOAT16_COMPILER_OPTIONS if compute_dtype is ElementDataType.BF16 else None
    return cast(_ForwardFunction, compile_program(execute, compiler_options=options))


def _require_finite(finite: jax.Array, operation: str) -> None:
    require_finite_status(
        finite,
        f"composed graph {operation} encountered a nonfinite defined intermediate",
        f"composed graph {operation} status authentication failed",
    )


def _admit_result(array: jax.Array) -> TensorView:
    return _STORAGE_OPERATIONS.admit_array(
        array,
        NormalizedLayoutTransform.identity(array.ndim),
    )


def _admit_forward_result(raw: GraphForwardArrays) -> ComposedForwardExecution:
    blocks: list[BlockActivationCacheEntry] = []
    residual_stream = _admit_result(raw.blocks[0].residual_stream)
    for block_number, block in enumerate(raw.blocks):
        next_raw = (
            raw.blocks[block_number + 1].residual_stream
            if block_number + 1 < len(raw.blocks)
            else raw.final_residual_stream
        )
        next_residual = _admit_result(next_raw)
        blocks.append(
            BlockActivationCacheEntry(
                block_number,
                residual_stream,
                _admit_result(block.mean_square),
                _admit_result(block.inverse_root_mean_square),
                _admit_result(block.normalized),
                _admit_result(block.up_projection),
                _admit_result(block.gate_projection),
                _admit_result(block.gated_activation),
                next_residual,
            )
        )
        residual_stream = next_residual
    return ComposedForwardExecution(
        _admit_result(raw.output),
        tuple(blocks),
        FinalNormalizationCacheEntry(
            residual_stream,
            _admit_result(raw.final_mean_square),
            _admit_result(raw.final_inverse_root_mean_square),
            _admit_result(raw.final_normalized),
        ),
    )


def execute_composed_forward(
    model: ModelConfiguration,
    parameter_views: tuple[TensorView, ...],
    compute_input: TensorView,
    compute_dtype: ElementDataType,
    *,
    programs: ProgramOwner | None = None,
) -> ComposedForwardExecution:
    """Execute the complete graph as one compiled candidate for FP32 or BF16."""

    parameter_arrays = tuple(_STORAGE_OPERATIONS.logical_array(view) for view in parameter_views)
    try:
        raw = _compiled_graph_forward.for_owner(programs)(model, compute_dtype)(
            parameter_arrays,
            _STORAGE_OPERATIONS.logical_array(compute_input),
        )
        _require_finite(raw.finite, "forward")
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"composed graph forward failed: {error}",
        ) from error
    return _admit_forward_result(raw)


def _cached_graph_arrays(cache: ActivationCache) -> GraphForwardArrays:
    blocks = tuple(
        BlockForwardArrays(
            _STORAGE_OPERATIONS.logical_array(block.residual_stream),
            _STORAGE_OPERATIONS.logical_array(block.mean_square),
            _STORAGE_OPERATIONS.logical_array(block.inverse_root_mean_square),
            _STORAGE_OPERATIONS.logical_array(block.normalized),
            _STORAGE_OPERATIONS.logical_array(block.up_projection),
            _STORAGE_OPERATIONS.logical_array(block.gate_projection),
            _STORAGE_OPERATIONS.logical_array(block.gated_activation),
        )
        for block in cache.blocks
    )
    final = cache.final_normalization
    output = _STORAGE_OPERATIONS.logical_array(cache.output)
    return GraphForwardArrays(
        _STORAGE_OPERATIONS.logical_array(cache.input_tensor),
        output,
        blocks,
        _STORAGE_OPERATIONS.logical_array(final.residual_stream),
        _STORAGE_OPERATIONS.logical_array(final.mean_square),
        _STORAGE_OPERATIONS.logical_array(final.inverse_root_mean_square),
        _STORAGE_OPERATIONS.logical_array(final.normalized),
        # Retained views have no stored aggregate; the compiled backward still checks them.
        None,
    )
