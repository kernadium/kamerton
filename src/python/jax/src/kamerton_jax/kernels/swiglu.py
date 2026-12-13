"""JAX-native GRAPH-001 SwiGLU forward evaluation with atomic publication."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)

from ._direct_route import (
    DirectExecutionResult,
    reauthenticate_input,
    require_direct_route,
    require_fresh_kernel_output,
)
from ._finiteness import _all_finite
from .errors import KernelError, KernelErrorCode
from .silu import _branch_stable_silu_value

_SWIGLU_RANK = 2


@dataclass(frozen=True, slots=True)
class SwiGluForwardResult(DirectExecutionResult):
    """One fresh gated activation plus exact direct-route observations."""

    gated_activation: TensorView
    up_projection_view_class: TensorViewClass
    gate_projection_view_class: TensorViewClass


def _swiglu_product(
    up_projection: jax.Array,
    gate_projection: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    # GRAPH-001/NUMERICS-001: SiLU is internal to U*SiLU(G), never a graph store.
    silu_gate = _branch_stable_silu_value(gate_projection)
    gated_activation = jnp.multiply(up_projection, silu_gate)
    finite = _all_finite(up_projection, gate_projection, silu_gate, gated_activation)
    return gated_activation, finite


_execute_swiglu_product = compile_program(_swiglu_product)


def swiglu_forward(
    up_projection: TensorView,
    gate_projection: TensorView,
) -> SwiGluForwardResult:
    """Evaluate compound SwiGLU from authenticated fp32 route-device raw branch operands."""

    _require_input_contract(up_projection, gate_projection)
    up_array = jax_backend.logical_array(up_projection)
    gate_array = jax_backend.logical_array(gate_projection)
    try:
        result_array, finite_flag = _execute_swiglu_product(up_array, gate_array)
        result_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "swiglu_forward encountered a nonfinite input or result",
            )
        gated_activation = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(_SWIGLU_RANK),
        )
        require_fresh_kernel_output(
            (up_projection, gate_projection),
            gated_activation,
            expected_shape=up_projection.descriptor.shape_dimensions,
            expected_dtype=ElementDataType.FP32,
            message="swiglu_forward must publish fresh fp32 storage with the input shape",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX swiglu_forward execution failed: {error}",
        ) from error
    return SwiGluForwardResult(
        gated_activation=gated_activation,
        up_projection_view_class=up_projection.view_class,
        gate_projection_view_class=gate_projection.view_class,
    )


def _require_input_contract(up_projection: TensorView, gate_projection: TensorView) -> None:
    reauthenticate_input(up_projection, "up_projection")
    reauthenticate_input(gate_projection, "gate_projection")
    if up_projection.descriptor.rank != _SWIGLU_RANK or (
        gate_projection.descriptor.rank != _SWIGLU_RANK
    ):
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "SwiGLU inputs must have rank two")
    if up_projection.descriptor.shape_dimensions != gate_projection.descriptor.shape_dimensions:
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "SwiGLU input dimensions must match exactly",
        )
    _require_direct_route((up_projection, gate_projection))


def _require_direct_route(views: tuple[TensorView, ...]) -> None:
    require_direct_route(views, "SwiGLU", "inputs")
