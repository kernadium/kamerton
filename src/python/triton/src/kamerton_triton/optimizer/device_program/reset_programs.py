"""Project-owned Triton formulas for python_triton optimizer neuron reset."""

import triton
import triton.language as tl

from .programs import _add_pair, _invalid_binary32, _is_negative_zero


@triton.jit(do_not_specialize=["element_count", "fixed_index"])
def _reset_parameter_slice_kernel(
    parameter_pointer,
    reset_values_pointer,
    next_parameter_pointer,
    status_pointer,
    element_count,
    row_count,
    column_count,
    fixed_index,
    reset_rows: tl.constexpr,
    block_size: tl.constexpr,
):
    """Copy one matrix and replace exactly one authenticated row or column."""

    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    row_offsets = offsets // column_count
    column_offsets = offsets % column_count
    selected = row_offsets == fixed_index if reset_rows else column_offsets == fixed_index
    reset_offsets = column_offsets if reset_rows else row_offsets
    parameter = tl.load(parameter_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    reset_value = tl.load(reset_values_pointer + reset_offsets, mask=mask, other=0.0).to(tl.float32)
    result = tl.where(selected, reset_value, parameter)
    tl.store(next_parameter_pointer + offsets, result, mask=mask)
    invalid = (_invalid_binary32(parameter) | _invalid_binary32(result)) & mask
    invalid_reset = _invalid_binary32(reset_value) & selected & mask
    invalid_shape = (row_offsets >= row_count) & mask
    if tl.reduce((invalid | invalid_reset | invalid_shape).to(tl.int32), 0, _add_pair) != 0:
        tl.atomic_or(status_pointer, 1)


@triton.jit(do_not_specialize=["element_count", "fixed_index"])
def _reset_binary32_moment_slice_kernel(
    first_moment_pointer,
    second_moment_pointer,
    next_first_moment_pointer,
    next_second_moment_pointer,
    status_pointer,
    element_count,
    row_count,
    column_count,
    fixed_index,
    reset_rows: tl.constexpr,
    block_size: tl.constexpr,
):
    """Copy a binary32 moment pair and zero one complete logical slice."""

    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    row_offsets = offsets // column_count
    column_offsets = offsets % column_count
    selected = row_offsets == fixed_index if reset_rows else column_offsets == fixed_index
    first = tl.load(first_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    second = tl.load(second_moment_pointer + offsets, mask=mask, other=0.0).to(tl.float32)
    next_first = tl.where(selected, 0.0, first)
    next_second = tl.where(selected, 0.0, second)
    tl.store(next_first_moment_pointer + offsets, next_first, mask=mask)
    tl.store(next_second_moment_pointer + offsets, next_second, mask=mask)
    invalid = (
        _invalid_binary32(first)
        | _invalid_binary32(second)
        | (second < 0.0)
        | (row_offsets >= row_count)
    ) & mask
    if tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0:
        tl.atomic_or(status_pointer, 1)


@triton.jit(do_not_specialize=["element_count", "fixed_index"])
def _zero_private_moment_slice_kernel(
    first_moment_pointer,
    second_moment_pointer,
    element_count,
    column_count,
    fixed_index,
    reset_rows: tl.constexpr,
    block_size: tl.constexpr,
):
    """Zero one slice only inside adapter-owned decoded q8 scratch storage."""

    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    row_offsets = offsets // column_count
    column_offsets = offsets % column_count
    selected = (row_offsets == fixed_index if reset_rows else column_offsets == fixed_index) & mask
    tl.store(first_moment_pointer + offsets, 0.0, mask=selected)
    tl.store(second_moment_pointer + offsets, 0.0, mask=selected)


@triton.jit(do_not_specialize=["element_count", "cohort_ordinal"])
def _reset_cohort_products_kernel(
    first_product_pointer,
    second_product_pointer,
    next_first_product_pointer,
    next_second_product_pointer,
    status_pointer,
    element_count,
    cohort_ordinal,
    block_size: tl.constexpr,
):
    """Copy both product vectors and reset one selected cohort to positive one."""

    offsets = tl.program_id(0) * block_size + tl.arange(0, block_size)
    mask = offsets < element_count
    first = tl.load(first_product_pointer + offsets, mask=mask, other=1.0).to(tl.float32)
    second = tl.load(second_product_pointer + offsets, mask=mask, other=1.0).to(tl.float32)
    selected = offsets == cohort_ordinal
    next_first = tl.where(selected, 1.0, first)
    next_second = tl.where(selected, 1.0, second)
    tl.store(next_first_product_pointer + offsets, next_first, mask=mask)
    tl.store(next_second_product_pointer + offsets, next_second, mask=mask)
    invalid = (
        _invalid_binary32(first)
        | _invalid_binary32(second)
        | (first < 0.0)
        | (first > 1.0)
        | (second < 0.0)
        | (second > 1.0)
        | ((first == 0.0) & _is_negative_zero(first))
        | ((second == 0.0) & _is_negative_zero(second))
    ) & mask
    if tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0:
        tl.atomic_or(status_pointer, 1)
