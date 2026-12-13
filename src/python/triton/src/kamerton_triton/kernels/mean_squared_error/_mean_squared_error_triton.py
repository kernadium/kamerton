"""Project-owned Triton IR for all-element mean-squared error."""

import triton
import triton.language as tl

from .._common_triton import (
    _add_pair,
    _clear_flag_kernel,
    _invalid_for_destination,
    _load_logical,
)

__all__ = [
    "_clear_flag_kernel",
    "_mean_squared_error_backward_kernel",
    "_mean_squared_error_finalize_kernel",
    "_mean_squared_error_partial_kernel",
]


@triton.jit(do_not_specialize=["element_count"])
def _mean_squared_error_partial_kernel(
    prediction_pointer,
    target_pointer,
    partial_sum_pointer,
    nonfinite_flag_pointer,
    prediction_layout_pointer,
    target_layout_pointer,
    element_count,
    prediction_storage_offset,
    target_storage_offset,
    rank: tl.constexpr,
    reduction_block_size: tl.constexpr,
):
    """Store one fixed-tree fp32 squared-error partial per logical block."""

    logical_index = (
        tl.program_id(0) * reduction_block_size + tl.arange(0, reduction_block_size)
    ).to(tl.int64)
    mask = logical_index < element_count
    prediction = _load_logical(
        prediction_pointer,
        logical_index,
        prediction_layout_pointer,
        prediction_storage_offset,
        mask,
        rank,
    )
    target = _load_logical(
        target_pointer,
        logical_index,
        target_layout_pointer,
        target_storage_offset,
        mask,
        rank,
    )
    difference = prediction - target
    squared_error = difference * difference
    partial_sum = tl.reduce(tl.where(mask, squared_error, 0.0), 0, _add_pair)
    tl.store(partial_sum_pointer + tl.program_id(0), partial_sum)
    invalid_element = (
        _invalid_for_destination(prediction, False)
        | _invalid_for_destination(target, False)
        | _invalid_for_destination(difference, False)
        | _invalid_for_destination(squared_error, False)
    ) & mask
    any_invalid = tl.reduce(invalid_element.to(tl.int32), 0, _add_pair) != 0
    any_invalid |= _invalid_for_destination(partial_sum, False)
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["partial_count", "element_count"])
def _mean_squared_error_finalize_kernel(
    partial_sum_pointer,
    loss_pointer,
    nonfinite_flag_pointer,
    partial_count,
    element_count,
    reduction_block_size: tl.constexpr,
):
    """Reduce fixed partials in one ordered program and store one fp32 scalar loss."""

    squared_error_sum = tl.zeros((), dtype=tl.float32)
    nonfinite = tl.zeros((), dtype=tl.int32)
    for start in range(0, partial_count, reduction_block_size):
        partial_index = (start + tl.arange(0, reduction_block_size)).to(tl.int64)
        mask = partial_index < partial_count
        partial = tl.load(
            partial_sum_pointer + partial_index,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        block_sum = tl.reduce(partial, 0, _add_pair)
        squared_error_sum += block_sum
        invalid_partial = _invalid_for_destination(partial, False) & mask
        nonfinite |= (tl.reduce(invalid_partial.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
        nonfinite |= _invalid_for_destination(block_sum, False).to(tl.int32)
        nonfinite |= _invalid_for_destination(squared_error_sum, False).to(tl.int32)
    loss = squared_error_sum / element_count
    tl.store(loss_pointer, loss)
    nonfinite |= _invalid_for_destination(loss, False).to(tl.int32)
    if nonfinite != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _mean_squared_error_backward_kernel(
    prediction_pointer,
    target_pointer,
    loss_gradient_pointer,
    prediction_gradient_pointer,
    nonfinite_flag_pointer,
    prediction_layout_pointer,
    target_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    prediction_storage_offset,
    target_storage_offset,
    loss_gradient_storage_offset,
    rank: tl.constexpr,
    block_size: tl.constexpr,
):
    """Evaluate the fp32 analytic gradient, then perform its compute-mode store."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    prediction = _load_logical(
        prediction_pointer,
        logical_index,
        prediction_layout_pointer,
        prediction_storage_offset,
        mask,
        rank,
    )
    target = _load_logical(
        target_pointer,
        logical_index,
        target_layout_pointer,
        target_storage_offset,
        mask,
        rank,
    )
    loss_gradient = tl.load(loss_gradient_pointer + loss_gradient_storage_offset).to(tl.float32)
    difference = prediction - target
    gradient_numerator = 2.0 * difference
    local_gradient = gradient_numerator / element_count
    prediction_gradient = local_gradient * loss_gradient
    tl.store(
        prediction_gradient_pointer + logical_index,
        prediction_gradient,
        mask=mask,
    )
    invalid = (
        _invalid_for_destination(prediction, False)
        | _invalid_for_destination(target, False)
        | _invalid_for_destination(loss_gradient, False)
        | _invalid_for_destination(difference, False)
        | _invalid_for_destination(gradient_numerator, False)
        | _invalid_for_destination(local_gradient, False)
        | _invalid_for_destination(prediction_gradient, destination_is_bfloat16)
    ) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)
