"""Project-owned Triton IR for GRAPH-001 RMSNorm forward and backward."""

import triton
import triton.language as tl

from .._common_triton import (
    _add_pair,
    _clear_flag_kernel,
    _invalid_for_destination,
)

__all__ = [
    "_clear_flag_kernel",
    "_rms_norm_forward_kernel",
    "_rms_norm_input_gradient_kernel",
    "_rms_norm_scale_gradient_finalize_kernel",
    "_rms_norm_scale_gradient_kernel",
    "_rms_norm_scale_gradient_partial_kernel",
]


@triton.jit
def _load_vector_value(pointer, storage_offset, columns, stride, mask):
    return tl.load(
        pointer + storage_offset + columns * stride,
        mask=mask,
        other=0.0,
    ).to(tl.float32)


@triton.jit
def _rms_norm_forward_two_pass(
    residual_row_origin,
    scale_pointer,
    epsilon_pointer,
    normalized_row_origin,
    mean_square_pointer,
    inverse_root_mean_square_pointer,
    row,
    model_width,
    destination_is_bfloat16: tl.constexpr,
    residual_column_stride,
    scale_storage_offset,
    scale_stride,
    block_width: tl.constexpr,
    retain_statistics: tl.constexpr,
):
    square_sum = tl.zeros((), dtype=tl.float32)
    nonfinite = tl.zeros((), dtype=tl.int32)
    for start in range(0, model_width, block_width):
        columns = start + tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        square = residual * residual
        square_sum += tl.reduce(square, 0, _add_pair)
        invalid_square = _invalid_for_destination(residual, False) | _invalid_for_destination(
            square, False
        )
        nonfinite |= (tl.reduce(invalid_square.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
    epsilon = tl.load(epsilon_pointer).to(tl.float32)
    mean_square = square_sum / model_width
    root_argument = mean_square + epsilon
    inverse_root_mean_square = 1.0 / tl.sqrt(root_argument)
    nonfinite |= (
        _invalid_for_destination(square_sum, False)
        | _invalid_for_destination(mean_square, False)
        | _invalid_for_destination(root_argument, False)
        | _invalid_for_destination(inverse_root_mean_square, False)
    ).to(tl.int32)
    if retain_statistics:
        tl.store(mean_square_pointer + row, mean_square)
        tl.store(inverse_root_mean_square_pointer + row, inverse_root_mean_square)
    for start in range(0, model_width, block_width):
        columns = start + tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        scale = _load_vector_value(scale_pointer, scale_storage_offset, columns, scale_stride, mask)
        normalized = (residual * inverse_root_mean_square) * scale
        tl.store(normalized_row_origin + columns, normalized, mask=mask)
        invalid = (
            _invalid_for_destination(residual, False)
            | _invalid_for_destination(scale, False)
            | _invalid_for_destination(normalized, destination_is_bfloat16)
        ) & mask
        nonfinite |= (tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
    return nonfinite


@triton.jit(do_not_specialize=["model_width"])
def _rms_norm_forward_kernel(
    residual_pointer,
    scale_pointer,
    epsilon_pointer,
    normalized_pointer,
    mean_square_pointer,
    inverse_root_mean_square_pointer,
    nonfinite_flag_pointer,
    model_width,
    destination_is_bfloat16: tl.constexpr,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    scale_storage_offset,
    scale_stride,
    block_width: tl.constexpr,
    retain_statistics: tl.constexpr,
    single_pass: tl.constexpr,
):
    """GRAPH-001: normalize by reciprocal root mean square, then apply the learned scale."""

    row = tl.program_id(0)
    residual_row_origin = residual_pointer + residual_storage_offset + row * residual_row_stride
    normalized_row_origin = normalized_pointer + row * model_width
    # NUMERICS-001 permits fp32-or-wider engine statistics. One program owns each complete row,
    # and the block width is a pure function of shape, so launch scheduling cannot reorder it.
    if single_pass:
        columns = tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        square = residual * residual
        square_sum = tl.reduce(square, 0, _add_pair)
        epsilon = tl.load(epsilon_pointer).to(tl.float32)
        mean_square = square_sum / model_width
        root_argument = mean_square + epsilon
        inverse_root_mean_square = 1.0 / tl.sqrt(root_argument)
        if retain_statistics:
            tl.store(mean_square_pointer + row, mean_square)
            tl.store(inverse_root_mean_square_pointer + row, inverse_root_mean_square)
        scale = _load_vector_value(scale_pointer, scale_storage_offset, columns, scale_stride, mask)
        normalized = (residual * inverse_root_mean_square) * scale
        tl.store(normalized_row_origin + columns, normalized, mask=mask)
        invalid_vec = (
            _invalid_for_destination(residual, False)
            | _invalid_for_destination(square, False)
            | _invalid_for_destination(scale, False)
            | _invalid_for_destination(normalized, destination_is_bfloat16)
        ) & mask
        nonfinite = (tl.reduce(invalid_vec.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
        nonfinite |= (
            _invalid_for_destination(square_sum, False)
            | _invalid_for_destination(mean_square, False)
            | _invalid_for_destination(root_argument, False)
            | _invalid_for_destination(inverse_root_mean_square, False)
        ).to(tl.int32)
    else:
        nonfinite = _rms_norm_forward_two_pass(
            residual_row_origin,
            scale_pointer,
            epsilon_pointer,
            normalized_row_origin,
            mean_square_pointer,
            inverse_root_mean_square_pointer,
            row,
            model_width,
            destination_is_bfloat16,
            residual_column_stride,
            scale_storage_offset,
            scale_stride,
            block_width,
            retain_statistics,
        )
    if nonfinite != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit
def _rms_norm_input_gradient_two_pass(
    residual_row_origin,
    scale_pointer,
    gradient_row_origin,
    inverse,
    input_gradient_row_origin,
    model_width,
    destination_is_bfloat16: tl.constexpr,
    residual_column_stride,
    scale_storage_offset,
    scale_stride,
    gradient_column_stride,
    block_width: tl.constexpr,
):
    projection_sum = tl.zeros((), dtype=tl.float32)
    nonfinite = _invalid_for_destination(inverse, False).to(tl.int32)
    for start in range(0, model_width, block_width):
        columns = start + tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        scale = _load_vector_value(scale_pointer, scale_storage_offset, columns, scale_stride, mask)
        gradient = _load_vector_value(gradient_row_origin, 0, columns, gradient_column_stride, mask)
        projection_term = (gradient * scale) * residual
        projection_sum += tl.reduce(projection_term, 0, _add_pair)
        invalid = (
            _invalid_for_destination(residual, False)
            | _invalid_for_destination(scale, False)
            | _invalid_for_destination(gradient, False)
            | _invalid_for_destination(projection_term, False)
        ) & mask
        nonfinite |= (tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
    projection = projection_sum / model_width
    inverse_cubed = (inverse * inverse) * inverse
    nonfinite |= (
        _invalid_for_destination(projection_sum, False)
        | _invalid_for_destination(projection, False)
        | _invalid_for_destination(inverse_cubed, False)
    ).to(tl.int32)
    for start in range(0, model_width, block_width):
        columns = start + tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        scale = _load_vector_value(scale_pointer, scale_storage_offset, columns, scale_stride, mask)
        gradient = _load_vector_value(gradient_row_origin, 0, columns, gradient_column_stride, mask)
        input_gradient = (gradient * scale) * inverse - residual * inverse_cubed * projection
        tl.store(input_gradient_row_origin + columns, input_gradient, mask=mask)
        invalid = _invalid_for_destination(input_gradient, destination_is_bfloat16) & mask
        nonfinite |= (tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
    return nonfinite


@triton.jit(do_not_specialize=["model_width"])
def _rms_norm_input_gradient_kernel(
    residual_pointer,
    scale_pointer,
    result_gradient_pointer,
    inverse_root_mean_square_pointer,
    input_gradient_pointer,
    nonfinite_flag_pointer,
    model_width,
    destination_is_bfloat16: tl.constexpr,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    scale_storage_offset,
    scale_stride,
    gradient_storage_offset,
    gradient_row_stride,
    gradient_column_stride,
    inverse_storage_offset,
    inverse_stride,
    block_width: tl.constexpr,
    single_pass: tl.constexpr,
):
    """GRAPH-001: apply scaled gradient minus its residual-direction projection."""

    row = tl.program_id(0)
    residual_row_origin = residual_pointer + residual_storage_offset + row * residual_row_stride
    gradient_row_origin = (
        result_gradient_pointer + gradient_storage_offset + row * gradient_row_stride
    )
    input_gradient_row_origin = input_gradient_pointer + row * model_width
    inverse = tl.load(
        inverse_root_mean_square_pointer + inverse_storage_offset + row * inverse_stride
    ).to(tl.float32)
    if single_pass:
        columns = tl.arange(0, block_width)
        mask = columns < model_width
        residual = _load_vector_value(residual_row_origin, 0, columns, residual_column_stride, mask)
        scale = _load_vector_value(scale_pointer, scale_storage_offset, columns, scale_stride, mask)
        gradient = _load_vector_value(gradient_row_origin, 0, columns, gradient_column_stride, mask)
        scaled_gradient = gradient * scale
        projection_term = scaled_gradient * residual
        projection_sum = tl.reduce(projection_term, 0, _add_pair)
        projection = projection_sum / model_width
        inverse_cubed = (inverse * inverse) * inverse
        input_gradient = scaled_gradient * inverse - residual * inverse_cubed * projection
        tl.store(input_gradient_row_origin + columns, input_gradient, mask=mask)
        invalid_vec = (
            _invalid_for_destination(residual, False)
            | _invalid_for_destination(scale, False)
            | _invalid_for_destination(gradient, False)
            | _invalid_for_destination(projection_term, False)
            | _invalid_for_destination(input_gradient, destination_is_bfloat16)
        ) & mask
        nonfinite = (tl.reduce(invalid_vec.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
        nonfinite |= (
            _invalid_for_destination(inverse, False)
            | _invalid_for_destination(projection_sum, False)
            | _invalid_for_destination(projection, False)
            | _invalid_for_destination(inverse_cubed, False)
        ).to(tl.int32)
    else:
        nonfinite = _rms_norm_input_gradient_two_pass(
            residual_row_origin,
            scale_pointer,
            gradient_row_origin,
            inverse,
            input_gradient_row_origin,
            model_width,
            destination_is_bfloat16,
            residual_column_stride,
            scale_storage_offset,
            scale_stride,
            gradient_column_stride,
            block_width,
        )
    if nonfinite != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit
def _accumulate_scale_gradient_range(
    residual_pointer,
    result_gradient_pointer,
    inverse_root_mean_square_pointer,
    row_begin,
    row_end,
    columns,
    column_mask,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    gradient_storage_offset,
    gradient_row_stride,
    gradient_column_stride,
    inverse_storage_offset,
    inverse_stride,
    block_columns: tl.constexpr,
    block_rows: tl.constexpr,
):
    scale_gradient = tl.zeros((block_columns,), dtype=tl.float32)
    nonfinite = tl.zeros((block_columns,), dtype=tl.int32)
    for row_start in range(row_begin, row_end, block_rows):
        rows = row_start + tl.arange(0, block_rows)
        row_mask = rows < row_end
        tile_mask = row_mask[:, None] & column_mask[None, :]
        residual = tl.load(
            residual_pointer
            + residual_storage_offset
            + rows[:, None] * residual_row_stride
            + columns[None, :] * residual_column_stride,
            mask=tile_mask,
            other=0.0,
        ).to(tl.float32)
        gradient = tl.load(
            result_gradient_pointer
            + gradient_storage_offset
            + rows[:, None] * gradient_row_stride
            + columns[None, :] * gradient_column_stride,
            mask=tile_mask,
            other=0.0,
        ).to(tl.float32)
        inverse = tl.load(
            inverse_root_mean_square_pointer + inverse_storage_offset + rows * inverse_stride,
            mask=row_mask,
            other=0.0,
        ).to(tl.float32)
        contribution = (gradient * residual) * inverse[:, None]
        scale_gradient += tl.reduce(contribution, 0, _add_pair)
        invalid = (
            _invalid_for_destination(residual, False)
            | _invalid_for_destination(gradient, False)
            | _invalid_for_destination(inverse[:, None], False)
            | _invalid_for_destination(contribution, False)
        ) & tile_mask
        nonfinite |= (tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0).to(tl.int32)
    return scale_gradient, nonfinite


@triton.jit(do_not_specialize=["batch_size", "model_width"])
def _rms_norm_scale_gradient_kernel(
    residual_pointer,
    result_gradient_pointer,
    inverse_root_mean_square_pointer,
    scale_gradient_pointer,
    nonfinite_flag_pointer,
    batch_size,
    model_width,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    gradient_storage_offset,
    gradient_row_stride,
    gradient_column_stride,
    inverse_storage_offset,
    inverse_stride,
    block_columns: tl.constexpr,
    block_rows: tl.constexpr,
):
    """GRAPH-001: sum result_gradient times residual times inverse root mean square."""

    columns = tl.program_id(0) * block_columns + tl.arange(0, block_columns)
    column_mask = columns < model_width
    scale_gradient, nonfinite = _accumulate_scale_gradient_range(
        residual_pointer,
        result_gradient_pointer,
        inverse_root_mean_square_pointer,
        0,
        batch_size,
        columns,
        column_mask,
        residual_storage_offset,
        residual_row_stride,
        residual_column_stride,
        gradient_storage_offset,
        gradient_row_stride,
        gradient_column_stride,
        inverse_storage_offset,
        inverse_stride,
        block_columns,
        block_rows,
    )
    tl.store(scale_gradient_pointer + columns, scale_gradient, mask=column_mask)
    nonfinite |= (_invalid_for_destination(scale_gradient, False) & column_mask).to(tl.int32)
    if tl.reduce(nonfinite, 0, _add_pair) != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["batch_size", "model_width"])
def _rms_norm_scale_gradient_partial_kernel(
    residual_pointer,
    result_gradient_pointer,
    inverse_root_mean_square_pointer,
    partial_pointer,
    nonfinite_flag_pointer,
    batch_size,
    model_width,
    residual_storage_offset,
    residual_row_stride,
    residual_column_stride,
    gradient_storage_offset,
    gradient_row_stride,
    gradient_column_stride,
    inverse_storage_offset,
    inverse_stride,
    split_count: tl.constexpr,
    block_columns: tl.constexpr,
    block_rows: tl.constexpr,
):
    """Stage 1 of fixed-split scale-gradient reduction: one ordered row chunk per split."""

    columns = tl.program_id(0) * block_columns + tl.arange(0, block_columns)
    column_mask = columns < model_width
    split_index = tl.program_id(1)
    chunk_rows = (batch_size + split_count - 1) // split_count
    row_begin = split_index * chunk_rows
    row_end = tl.minimum(row_begin + chunk_rows, batch_size)
    partial, nonfinite = _accumulate_scale_gradient_range(
        residual_pointer,
        result_gradient_pointer,
        inverse_root_mean_square_pointer,
        row_begin,
        row_end,
        columns,
        column_mask,
        residual_storage_offset,
        residual_row_stride,
        residual_column_stride,
        gradient_storage_offset,
        gradient_row_stride,
        gradient_column_stride,
        inverse_storage_offset,
        inverse_stride,
        block_columns,
        block_rows,
    )
    tl.store(partial_pointer + split_index * model_width + columns, partial, mask=column_mask)
    nonfinite |= (_invalid_for_destination(partial, False) & column_mask).to(tl.int32)
    if tl.reduce(nonfinite, 0, _add_pair) != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["model_width"])
def _rms_norm_scale_gradient_finalize_kernel(
    partial_pointer,
    scale_gradient_pointer,
    nonfinite_flag_pointer,
    model_width,
    split_count: tl.constexpr,
    block_columns: tl.constexpr,
):
    """Stage 2: sum fixed split partials in exact ascending split order 0..split_count-1."""

    columns = tl.program_id(0) * block_columns + tl.arange(0, block_columns)
    column_mask = columns < model_width
    scale_gradient = tl.zeros((block_columns,), dtype=tl.float32)
    nonfinite = tl.zeros((block_columns,), dtype=tl.int32)
    for split_index in tl.static_range(0, split_count):
        partial = tl.load(
            partial_pointer + split_index * model_width + columns,
            mask=column_mask,
            other=0.0,
        ).to(tl.float32)
        scale_gradient += partial
        nonfinite |= (
            (
                _invalid_for_destination(partial, False)
                | _invalid_for_destination(scale_gradient, False)
            )
            & column_mask
        ).to(tl.int32)
    tl.store(scale_gradient_pointer + columns, scale_gradient, mask=column_mask)
    if tl.reduce(nonfinite, 0, _add_pair) != 0:
        tl.atomic_or(nonfinite_flag_pointer, 1)
