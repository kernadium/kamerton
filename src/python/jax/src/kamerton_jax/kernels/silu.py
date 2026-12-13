"""JAX-native GRAPH-001 SiLU forward evaluation with atomic publication."""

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


@dataclass(frozen=True, slots=True)
class SiluForwardResult(DirectExecutionResult):
    """One fresh SiLU result plus exact direct-route observations."""

    silu_gate: TensorView
    gate_projection_view_class: TensorViewClass


def _branch_stable_sigmoid(gate_projection: jax.Array) -> jax.Array:
    # GRAPH-001 sigmoid_gate = 1 / (1 + exp(-g)) for g >= 0, else exp(g) / (1 + exp(g)):
    # both branches exponentiate a non-positive value, so neither overflows.
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    nonnegative = gate_projection >= zero
    exponential = jnp.exp(jnp.where(nonnegative, -gate_projection, gate_projection))
    denominator = one + exponential
    return jnp.where(nonnegative, one / denominator, exponential / denominator)


def _branch_stable_silu_value(gate_projection: jax.Array) -> jax.Array:
    # GRAPH-001: silu_gate = gate_projection * sigmoid_gate.
    return gate_projection * _branch_stable_sigmoid(gate_projection)


def _branch_stable_silu(gate_projection: jax.Array) -> tuple[jax.Array, jax.Array]:
    silu_gate = _branch_stable_silu_value(gate_projection)
    finite = _all_finite(gate_projection, silu_gate)
    return silu_gate, finite


_execute_branch_stable_silu = compile_program(_branch_stable_silu)


def silu_forward(gate_projection: TensorView) -> SiluForwardResult:
    """Evaluate branch-stable SiLU for one authenticated canonical fp32 route-device view."""

    _require_input_contract(gate_projection)
    gate_array = jax_backend.logical_array(gate_projection)
    try:
        result_array, finite_flag = _execute_branch_stable_silu(gate_array)
        result_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "silu_forward encountered a nonfinite input or result",
            )
        silu_gate = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(gate_projection.descriptor.rank),
        )
        require_fresh_kernel_output(
            (gate_projection,),
            silu_gate,
            expected_shape=gate_projection.descriptor.shape_dimensions,
            expected_dtype=ElementDataType.FP32,
            message="silu_forward must publish fresh fp32 storage with the input shape",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX silu_forward execution failed: {error}",
        ) from error
    return SiluForwardResult(
        silu_gate=silu_gate,
        gate_projection_view_class=gate_projection.view_class,
    )


def _require_input_contract(gate_projection: TensorView) -> None:
    reauthenticate_input(gate_projection, "gate_projection")
    descriptor = gate_projection.descriptor
    if descriptor.storage_extent_elements == 0 or any(
        dimension == 0 for dimension in descriptor.shape_dimensions
    ):
        raise KernelError(KernelErrorCode.EMPTY_SHAPE, "silu_forward shape must be nonempty")
    _require_direct_route((gate_projection,))


def _require_direct_route(views: tuple[TensorView, ...]) -> None:
    require_direct_route(views, "SiLU", "operands")
