"""JAX-native GRAPH-001 mean-squared-error forward evaluation."""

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
class MeanSquaredErrorForwardResult(DirectExecutionResult):
    """One fresh scalar loss plus exact direct-route observations."""

    loss: TensorView
    prediction_view_class: TensorViewClass
    target_view_class: TensorViewClass


def _mean_squared_error(
    prediction: jax.Array,
    target: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    loss, finite, _squared_error = _mean_squared_error_terms(prediction, target)
    return loss, finite


def _mean_squared_error_terms(
    prediction: jax.Array,
    target: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Keep same-evaluation squared differences for capture, not scalar re-reduction."""
    # GRAPH-001 mean squared error: loss = sum((prediction - target)**2) / element_count,
    # one fp32 sum over every element followed by one division.
    error = prediction - target
    squared_error = error * error
    error_sum = jnp.sum(squared_error, dtype=jnp.float32)
    element_count = jnp.asarray(prediction.size, dtype=jnp.float32)
    loss = error_sum / element_count
    finite = (
        _all_finite(prediction, target, error, squared_error)
        & jnp.isfinite(error_sum)
        & jnp.isfinite(loss)
    )
    return loss, finite, squared_error


_execute_mean_squared_error = compile_program(_mean_squared_error)


def mean_squared_error_forward(
    prediction: TensorView,
    target: TensorView,
) -> MeanSquaredErrorForwardResult:
    """Reduce one authenticated prediction/target pair to its fp32 mean loss."""

    _require_input_contract(prediction, target)
    prediction_array = jax_backend.logical_array(prediction)
    target_array = jax_backend.logical_array(target)
    try:
        loss_array, finite_flag = _execute_mean_squared_error(
            prediction_array,
            target_array,
        )
        loss_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "mean_squared_error_forward encountered a nonfinite input or result",
            )
        loss = jax_backend.admit_array(
            loss_array,
            NormalizedLayoutTransform.identity(0),
        )
        require_fresh_kernel_output(
            (prediction, target),
            loss,
            expected_shape=(),
            expected_dtype=ElementDataType.FP32,
            message="mean_squared_error_forward must publish one fresh fp32 scalar",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX mean_squared_error_forward execution failed: {error}",
        ) from error
    return MeanSquaredErrorForwardResult(
        loss=loss,
        prediction_view_class=prediction.view_class,
        target_view_class=target.view_class,
    )


def _require_input_contract(prediction: TensorView, target: TensorView) -> None:
    for view, role in ((prediction, "prediction"), (target, "target")):
        reauthenticate_input(view, role)
    if prediction.descriptor.shape_dimensions != target.descriptor.shape_dimensions:
        raise KernelError(
            KernelErrorCode.SHAPE_MISMATCH,
            "mean-squared-error prediction and target shapes must match",
        )
    if prediction.descriptor.rank == 0:
        raise KernelError(
            KernelErrorCode.EMPTY_SHAPE,
            "mean_squared_error_forward shape must be nonempty",
        )
    require_direct_route((prediction, target), "mean-squared-error", "inputs")
