"""Project-owned Triton IR for GRAPH-001 residual forward and backward."""

import triton
import triton.language as tl

from .._common_triton import _add_pair, _clear_flag_kernel

__all__ = [
    "_clear_flag_kernel",
    "_residual_backward_kernel",
    "_residual_forward_kernel",
]


@triton.jit(do_not_specialize=["element_count"])
def _residual_forward_kernel(
    residual_stream_pointer,
    down_projection_pointer,
    next_residual_stream_pointer,
    nonfinite_flag_pointer,
    element_count,
    model_width,
    destination_is_bfloat16: tl.constexpr,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    down_projection_storage_offset,
    down_projection_row_stride,
    down_projection_column_stride,
    block_size: tl.constexpr,
):
    # One program owns block_size consecutive row-major elements, as the activation kernels do;
    # each element is still added and stored alone, so the result bits are the per-element ones.
    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    batch_index = logical_index // model_width
    model_column = logical_index % model_width
    residual_address = (
        residual_stream_pointer
        + residual_storage_offset
        + batch_index * residual_row_stride
        + model_column * residual_column_stride
    )
    down_projection_address = (
        down_projection_pointer
        + down_projection_storage_offset
        + batch_index * down_projection_row_stride
        + model_column * down_projection_column_stride
    )
    residual_stream = tl.load(residual_address, mask=mask, other=0.0).to(tl.float32)
    down_projection = tl.load(down_projection_address, mask=mask, other=0.0).to(tl.float32)
    # NUMERICS-001: residual_add evaluates in fp32-or-wider, then performs one declared store.
    next_residual_stream = residual_stream + down_projection
    tl.store(next_residual_stream_pointer + logical_index, next_residual_stream, mask=mask)

    # Contract-derived IEEE-754 limits. 0x7f7f8000 is the exact binary32 midpoint whose
    # round-to-nearest-even bfloat16 destination is infinity rather than maximum finite 0x7f7f.
    maximum_binary32 = 3.4028234663852886e38
    destination_overflow = tl.abs(next_residual_stream) > maximum_binary32
    if destination_is_bfloat16:
        bfloat16_infinity_midpoint = 3.39617752923046e38
        destination_overflow = tl.abs(next_residual_stream) >= bfloat16_infinity_midpoint
    nonfinite = (
        (residual_stream != residual_stream)
        | (down_projection != down_projection)
        | (next_residual_stream != next_residual_stream)
        | (tl.abs(residual_stream) > maximum_binary32)
        | (tl.abs(down_projection) > maximum_binary32)
        | destination_overflow
    ) & mask
    # Integer atomic OR only publishes whether any lane was nonfinite; it is not a floating-point
    # reduction or arithmetic fallback.
    any_nonfinite = tl.reduce(nonfinite.to(tl.int32), 0, _add_pair) != 0
    # Finite blocks skip the flag: OR with zero changes nothing.
    if any_nonfinite:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _residual_backward_kernel(
    result_gradient_pointer,
    residual_stream_gradient_pointer,
    down_projection_gradient_pointer,
    nonfinite_flag_pointer,
    element_count,
    model_width,
    result_gradient_storage_offset,
    result_gradient_row_stride,
    result_gradient_column_stride,
    block_size: tl.constexpr,
):
    # One program owns block_size consecutive row-major elements, as the activation kernels do.
    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    batch_index = logical_index // model_width
    model_column = logical_index % model_width
    source_address = (
        result_gradient_pointer
        + result_gradient_storage_offset
        + batch_index * result_gradient_row_stride
        + model_column * result_gradient_column_stride
    )
    result_gradient = tl.load(source_address, mask=mask, other=0.0).to(tl.float32)
    # GRAPH-001: both derivatives of a residual sum are one, so each output is a fresh copy.
    tl.store(residual_stream_gradient_pointer + logical_index, result_gradient, mask=mask)
    tl.store(down_projection_gradient_pointer + logical_index, result_gradient, mask=mask)

    # Contract-derived IEEE-754 maximum-finite binary32 magnitude. The limit changes only if the
    # fp32 compute-storage route selected by NUMERICS-001 changes.
    maximum_binary32 = 3.4028234663852886e38
    nonfinite = (
        (result_gradient != result_gradient) | (tl.abs(result_gradient) > maximum_binary32)
    ) & mask
    any_nonfinite = tl.reduce(nonfinite.to(tl.int32), 0, _add_pair) != 0
    # Finite blocks skip the flag: OR with zero changes nothing.
    if any_nonfinite:
        tl.atomic_or(nonfinite_flag_pointer, 1)
