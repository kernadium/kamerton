"""Project-owned Triton IR for explicit compute-storage conversion."""

import triton
import triton.language as tl

from .._common_triton import (
    _add_pair,
    _clear_flag_kernel,
    _invalid_for_destination,
    _load_logical,
    _logical_address,
)

__all__ = [
    "_clear_flag_kernel",
    "_dtype_conversion_kernel",
    "_tensor_conversion_kernel",
]


@triton.jit
def _round_right_to_nearest_even(value, shift):
    """Round one unsigned significand after an exact right shift."""

    one = tl.full(value.shape, 1, tl.uint64)
    quantum = one << shift
    quotient = value >> shift
    remainder = value & (quantum - 1)
    midpoint = quantum >> 1
    increment = (remainder > midpoint) | ((remainder == midpoint) & ((quotient & 1) != 0))
    return quotient + increment.to(tl.uint64)


@triton.jit
def _convert_binary64_bits(source_bits, destination_is_bfloat16: tl.constexpr):
    """Apply the asset-pinned direct binary64 RNE route without fp32 fallback."""

    fraction_bit_count = 7 if destination_is_bfloat16 else 23
    sign_mask = 0x8000 if destination_is_bfloat16 else 0x80000000
    infinity = 0x7F80 if destination_is_bfloat16 else 0x7F800000
    canonical_nan = 0x7FC0 if destination_is_bfloat16 else 0x7FC00000
    maximum_target_exponent = 127
    minimum_normal_exponent = -126
    binary64_exponent_all_ones = 0x7FF

    stored_exponent = (source_bits >> 52) & 0x7FF
    fraction = source_bits & 0x000FFFFFFFFFFFFF
    exponent = stored_exponent.to(tl.int64) - 1023
    significand = (1 << 52) | fraction

    normal_shift = 52 - fraction_bit_count
    normal_rounded = _round_right_to_nearest_even(significand, normal_shift)
    hidden_bit = 1 << fraction_bit_count
    carry = normal_rounded == hidden_bit << 1
    normal_exponent = exponent + carry.to(tl.int64)
    normal_significand = tl.where(carry, hidden_bit, normal_rounded)
    normal_magnitude = (
        (normal_exponent + maximum_target_exponent).to(tl.uint64) << fraction_bit_count
    ) | (normal_significand & (hidden_bit - 1))
    normal_magnitude = tl.where(
        normal_exponent > maximum_target_exponent,
        infinity,
        normal_magnitude,
    )

    subnormal_shift = 52 + minimum_normal_exponent - fraction_bit_count - exponent
    safe_subnormal_shift = tl.maximum(1, tl.minimum(63, subnormal_shift))
    subnormal_magnitude = _round_right_to_nearest_even(
        significand,
        safe_subnormal_shift,
    )
    too_small = exponent < minimum_normal_exponent - fraction_bit_count - 1
    finite_magnitude = tl.where(
        exponent > maximum_target_exponent,
        infinity,
        tl.where(
            exponent < minimum_normal_exponent,
            tl.where(too_small, 0, subnormal_magnitude),
            normal_magnitude,
        ),
    )
    special_magnitude = tl.where(fraction == 0, infinity, canonical_nan)
    magnitude = tl.where(
        stored_exponent == binary64_exponent_all_ones,
        special_magnitude,
        tl.where(stored_exponent == 0, 0, finite_magnitude),
    )
    sign = tl.where((source_bits >> 63) != 0, sign_mask, 0)
    return sign | magnitude, stored_exponent == binary64_exponent_all_ones


@triton.jit(do_not_specialize=["element_count"])
def _dtype_conversion_kernel(
    source_pointer,
    result_pointer,
    nonfinite_flag_pointer,
    source_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    source_storage_offset,
    rank: tl.constexpr,
    block_size: tl.constexpr,
):
    """Load in fp32, perform the declared store, and aggregate strict status."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    value = _load_logical(
        source_pointer,
        logical_index,
        source_layout_pointer,
        source_storage_offset,
        mask,
        rank,
    )
    tl.store(result_pointer + logical_index, value, mask=mask)
    invalid = _invalid_for_destination(value, destination_is_bfloat16) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)


@triton.jit(do_not_specialize=["element_count"])
def _tensor_conversion_kernel(
    source_pointer,
    destination_bits_pointer,
    nonfinite_flag_pointer,
    source_layout_pointer,
    element_count,
    destination_is_bfloat16: tl.constexpr,
    source_storage_offset,
    rank: tl.constexpr,
    block_size: tl.constexpr,
):
    """Convert fp64 bits directly and publish only unsigned private destination storage."""

    logical_index = (tl.program_id(0) * block_size + tl.arange(0, block_size)).to(tl.int64)
    mask = logical_index < element_count
    source_address = _logical_address(
        source_pointer,
        logical_index,
        source_layout_pointer,
        source_storage_offset,
        rank,
    )
    source = tl.load(source_address, mask=mask, other=0.0)
    source_bits = source.to(tl.uint64, bitcast=True)
    destination_bits, source_nonfinite = _convert_binary64_bits(
        source_bits,
        destination_is_bfloat16,
    )
    tl.store(destination_bits_pointer + logical_index, destination_bits, mask=mask)
    exponent_mask = 0x7F80 if destination_is_bfloat16 else 0x7F800000
    destination_nonfinite = (destination_bits & exponent_mask) == exponent_mask
    invalid = (source_nonfinite | destination_nonfinite) & mask
    any_invalid = tl.reduce(invalid.to(tl.int32), 0, _add_pair) != 0
    if any_invalid:
        tl.atomic_or(nonfinite_flag_pointer, 1)
