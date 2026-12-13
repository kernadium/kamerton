"""JAX-native stable softmax-cross-entropy forward evaluation."""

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
    require_fresh_kernel_outputs,
    require_route_device,
)
from ._finiteness import _reduce_all, _row_finite
from .errors import KernelError, KernelErrorCode

_LOGITS_RANK = 2
_CLASS_INDEX_RANK = 1


@dataclass(frozen=True, slots=True)
class SoftmaxCrossEntropyForwardResult(DirectExecutionResult):
    """One fresh loss and probability tensor plus direct-route observations."""

    loss: TensorView
    softmax_probability: TensorView
    logits_view_class: TensorViewClass
    class_index_view_class: TensorViewClass


def _class_indices_in_range(class_index: jax.Array, output_width: int) -> jax.Array:
    width = jnp.asarray(output_width, dtype=jnp.uint32)
    return _reduce_all(class_index < width)


def _stable_softmax_cross_entropy(
    logits: jax.Array,
    class_index: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    loss, probability, finite, _row_loss = _stable_softmax_cross_entropy_with_rows(
        logits, class_index
    )
    return loss, probability, finite


def _stable_softmax_cross_entropy_with_rows(
    logits: jax.Array,
    class_index: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Retain row terms from this same loss evaluation, before the unchanged batch reduction."""
    # GRAPH-001 stable softmax cross entropy, per row with maximum m at first argmax k and class y:
    # Separating column k changes the denominator summation order from sum_j exp(logits_j - m) to
    # 1.0 + sum_{j != k} exp(logits_j - m) so log1p(non_maximum_sum) avoids near-zero log(1 + s)
    # cancellation in binary32 while tied maxima still contribute 1.0 to non_maximum_sum.
    # Selecting first-argmax and target logits via equal-rank column masks and shifting by adding
    # (-row_maximum) keeps the forward values IEEE-identical while emitting rank-matched StableHLO
    # and pure-add reductions under jax.vjp for downstream StableHLO compilers (including IREE).
    output_width = logits.shape[1]
    columns = jnp.arange(output_width, dtype=jnp.uint32)[jnp.newaxis, :]
    detached_logits = jax.lax.stop_gradient(logits)
    detached_maximum = jnp.max(detached_logits, axis=1)
    first_max_column = jnp.min(
        jnp.where(
            detached_logits == detached_maximum[:, jnp.newaxis],
            columns,
            jnp.asarray(output_width, dtype=jnp.uint32),
        ),
        axis=1,
    )
    is_maximum = columns == first_max_column[:, jnp.newaxis]
    row_maximum = jnp.sum(
        jnp.where(is_maximum, logits, jnp.asarray(0.0, dtype=jnp.float32)),
        axis=1,
        dtype=jnp.float32,
    )
    shifted_logits = logits + (-row_maximum)[:, jnp.newaxis]
    exponentials = jnp.exp(shifted_logits)
    non_maximum_exponentials = jnp.where(
        is_maximum,
        jnp.asarray(0.0, dtype=jnp.float32),
        exponentials,
    )
    non_maximum_sum = jnp.sum(non_maximum_exponentials, axis=1, dtype=jnp.float32)
    denominator = jnp.asarray(1.0, dtype=jnp.float32) + non_maximum_sum
    softmax_probability = exponentials / denominator[:, jnp.newaxis]
    is_selected = columns == class_index[:, jnp.newaxis]
    # Zero the column when y == k so jax.vjp does not add +1/B from row_maximum and then
    # subtract 1/B from -selected_logits, avoiding catastrophic binary32 gradient cancellation.
    row_shift = jnp.sum(
        jnp.where(
            is_maximum == is_selected,
            jnp.asarray(0.0, dtype=jnp.float32),
            jnp.where(is_maximum, logits, -logits),
        ),
        axis=1,
        dtype=jnp.float32,
    )
    row_loss = jnp.log1p(non_maximum_sum) + row_shift
    loss_sum = jnp.sum(row_loss, dtype=jnp.float32)
    batch_size = jnp.asarray(logits.shape[0], dtype=jnp.float32)
    loss = loss_sum / batch_size
    row_finite = (
        _row_finite(logits, shifted_logits, exponentials, softmax_probability)
        & jnp.isfinite(non_maximum_sum)
        & jnp.isfinite(denominator)
        & jnp.isfinite(row_loss)
    )
    finite = _reduce_all(row_finite) & jnp.isfinite(loss_sum) & jnp.isfinite(loss)
    return loss, softmax_probability, finite, row_loss


_execute_class_validation = compile_program(_class_indices_in_range)
_execute_softmax_cross_entropy = compile_program(_stable_softmax_cross_entropy)


def softmax_cross_entropy_forward(
    logits: TensorView,
    class_index: TensorView,
) -> SoftmaxCrossEntropyForwardResult:
    """Evaluate stable row softmax and batch-mean cross entropy on the route's device."""

    _require_input_contract(logits, class_index)
    logits_array = jax_backend.logical_array(logits)
    class_index_array = jax_backend.logical_array(class_index)
    try:
        range_flag = _execute_class_validation(
            class_index_array,
            logits.descriptor.shape_dimensions[1],
        )
        if not bool(jax.device_get(range_flag)):
            raise KernelError(
                KernelErrorCode.CLASS_INDEX_OUT_OF_RANGE,
                "softmax cross entropy requires every class index to be within output width",
            )
        loss_array, probability_array, finite_flag = _execute_softmax_cross_entropy(
            logits_array,
            class_index_array,
        )
        loss_array.block_until_ready()
        probability_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "softmax_cross_entropy_forward encountered a nonfinite input or result",
            )
        loss = jax_backend.admit_array(
            loss_array,
            NormalizedLayoutTransform.identity(0),
        )
        probability = jax_backend.admit_array(
            probability_array,
            NormalizedLayoutTransform.identity(_LOGITS_RANK),
        )
        require_fresh_kernel_outputs(
            (logits, class_index),
            (loss, probability),
            expected_shapes=((), logits.descriptor.shape_dimensions),
            expected_dtype=ElementDataType.FP32,
            message=(
                "softmax_cross_entropy_forward must publish fresh fp32 scalar and "
                "probability storage"
            ),
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX softmax_cross_entropy_forward execution failed: {error}",
        ) from error
    return SoftmaxCrossEntropyForwardResult(
        loss=loss,
        softmax_probability=probability,
        logits_view_class=logits.view_class,
        class_index_view_class=class_index.view_class,
    )


def _require_input_contract(logits: TensorView, class_index: TensorView) -> None:
    for view, role in ((logits, "logits"), (class_index, "class_index")):
        reauthenticate_input(view, role)
    if logits.descriptor.rank != _LOGITS_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "softmax-cross-entropy logits must have rank two",
        )
    if class_index.descriptor.rank != _CLASS_INDEX_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "softmax-cross-entropy class_index must have rank one",
        )
    if class_index.descriptor.shape_dimensions != (logits.descriptor.shape_dimensions[0],):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "softmax-cross-entropy batch dimensions must agree",
        )
    if (
        logits.descriptor.element_dtype is not ElementDataType.FP32
        or class_index.descriptor.element_dtype is not ElementDataType.UINT32
        or logits.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or class_index.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    ):
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "the direct JAX softmax-cross-entropy route requires canonical fp32 logits and "
            "uint32 class indices",
        )
    if not jax_backend.same_device(logits, class_index):
        raise KernelError(
            KernelErrorCode.DEVICE_MISMATCH,
            "softmax-cross-entropy inputs must inhabit the same exact device",
        )
    require_route_device(logits, "the direct JAX softmax-cross-entropy route")
