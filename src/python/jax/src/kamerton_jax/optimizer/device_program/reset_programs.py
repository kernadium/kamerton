"""Project-owned JAX formulas for python_jax optimizer neuron reset."""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import lax

from .programs import (
    _any_along_last_axis,
    _finite_status,
    _reduce_any,
    float32_from_float64,
    float64_from_float32,
    magnitude_bits,
)

type DeviceValue = Any

_optimization_barrier: Callable[[DeviceValue], DeviceValue] = lax.optimization_barrier
_Q8_BLOCK_SIZE = 256  # contract: OPT-STATE-001 256-value q8 block; not a hardware value.
_SIGNED_ZERO_CODE = 127
_UNSIGNED_ZERO_CODE = 0
_Q8_ENDPOINT_CODE = 255
type Q8ResetOperands = tuple[
    DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue
]


def reset_parameter_row(
    parameter: DeviceValue, reset_values: DeviceValue, *, fixed_index: int
) -> tuple[DeviceValue, DeviceValue]:
    """Return a fresh matrix with exactly one authenticated row replaced."""

    result = parameter.at[fixed_index, :].set(reset_values)
    return result, _finite_status(parameter, reset_values, result)


def reset_parameter_column(
    parameter: DeviceValue,
    reset_values: DeviceValue,
    *,
    fixed_index: int,
) -> tuple[DeviceValue, DeviceValue]:
    """Return a fresh matrix with exactly one authenticated column replaced."""

    result = parameter.at[:, fixed_index].set(reset_values)
    return result, _finite_status(parameter, reset_values, result)


def _reset_binary32(
    first_moment: DeviceValue,
    second_moment: DeviceValue,
    *,
    fixed_index: int,
    axis: int,
) -> tuple[DeviceValue, DeviceValue, DeviceValue]:
    index = (fixed_index, slice(None)) if axis == 0 else (slice(None), fixed_index)
    next_first = first_moment.at[index].set(jnp.float32(0.0))
    next_second = second_moment.at[index].set(jnp.float32(0.0))
    invalid = _finite_status(first_moment, second_moment, next_first, next_second)
    invalid |= _reduce_any(second_moment < jnp.float32(0.0))
    return next_first, next_second, invalid


def reset_binary32_moments_row(
    first_moment: DeviceValue,
    second_moment: DeviceValue,
    *,
    fixed_index: int,
) -> tuple[DeviceValue, DeviceValue, DeviceValue]:
    """Zero one row of a resident fp32 moment pair."""

    return _reset_binary32(first_moment, second_moment, fixed_index=fixed_index, axis=0)


def reset_binary32_moments_column(
    first_moment: DeviceValue,
    second_moment: DeviceValue,
    *,
    fixed_index: int,
) -> tuple[DeviceValue, DeviceValue, DeviceValue]:
    """Zero one column of a resident fp32 moment pair."""

    return _reset_binary32(first_moment, second_moment, fixed_index=fixed_index, axis=1)


def _decode_q8(
    code: DeviceValue,
    scale: DeviceValue,
    codebook: DeviceValue,
) -> DeviceValue:
    flat_code = code.reshape((-1,))
    blocks = jnp.arange(flat_code.size, dtype=jnp.int32) // _Q8_BLOCK_SIZE
    decoded = float32_from_float64(
        float64_from_float32(scale)[blocks]
        * float64_from_float32(codebook[flat_code.astype(jnp.int32)])
    )
    return _optimization_barrier(jnp.asarray(decoded, dtype=jnp.float32))


def _q8_input_is_invalid(
    first_storage: tuple[DeviceValue, DeviceValue, DeviceValue],
    second_storage: tuple[DeviceValue, DeviceValue, DeviceValue],
) -> DeviceValue:
    first_code, first_scale, first = first_storage
    second_code, second_scale, second = second_storage
    element_count = first_code.size
    padded_count = first_scale.size * _Q8_BLOCK_SIZE
    padding = padded_count - element_count
    mask = jnp.arange(padded_count, dtype=jnp.int32) < element_count
    mask = mask.reshape((-1, _Q8_BLOCK_SIZE))
    first_blocks = jnp.pad(
        first_code.reshape((-1,)),
        (0, padding),
        constant_values=_SIGNED_ZERO_CODE,
    ).reshape((-1, _Q8_BLOCK_SIZE))
    second_blocks = jnp.pad(
        second_code.reshape((-1,)),
        (0, padding),
        constant_values=_UNSIGNED_ZERO_CODE,
    ).reshape((-1, _Q8_BLOCK_SIZE))
    first_endpoint = _any_along_last_axis(
        ((first_blocks == 0) | (first_blocks == _Q8_ENDPOINT_CODE)) & mask
    )
    second_endpoint = _any_along_last_axis((second_blocks == _Q8_ENDPOINT_CODE) & mask)
    invalid_first_block = jnp.where(
        magnitude_bits(first_scale) == 0,
        _any_along_last_axis((first_blocks != _SIGNED_ZERO_CODE) & mask),
        ~first_endpoint,
    )
    invalid_second_block = jnp.where(
        magnitude_bits(second_scale) == 0,
        _any_along_last_axis((second_blocks != _UNSIGNED_ZERO_CODE) & mask),
        ~second_endpoint,
    )
    invalid_scale = (
        ~jnp.isfinite(first_scale)
        | ~jnp.isfinite(second_scale)
        | (first_scale < jnp.float32(0.0))
        | (second_scale < jnp.float32(0.0))
        | ((first_scale == jnp.float32(0.0)) & jnp.signbit(first_scale))
        | ((second_scale == jnp.float32(0.0)) & jnp.signbit(second_scale))
    )
    return (
        _reduce_any(invalid_scale | invalid_first_block | invalid_second_block)
        | _finite_status(first, second)
        | _reduce_any(second < jnp.float32(0.0))
    )


def _nearest_code(normalized: DeviceValue, codebook: DeviceValue) -> DeviceValue:
    normalized_f64 = float64_from_float32(normalized)
    codebook_f64 = float64_from_float32(codebook)
    lower = jnp.zeros(normalized.shape, dtype=jnp.int32)
    upper = jnp.full(normalized.shape, 255, dtype=jnp.int32)
    for _search_round in range(8):
        middle = (lower + upper) // 2
        move_right = codebook_f64[middle] < normalized_f64
        lower = jnp.where(move_right, middle + 1, lower)
        upper = jnp.where(move_right, upper, middle)
    upper_code = lower
    lower_code = jnp.maximum(0, upper_code - 1)
    lower_distance = jnp.abs(normalized_f64 - codebook_f64[lower_code])
    upper_distance = jnp.abs(codebook_f64[upper_code] - normalized_f64)
    return jnp.where(lower_distance <= upper_distance, lower_code, upper_code).astype(jnp.uint8)


def _encode_block(
    values: DeviceValue, codebook: DeviceValue, *, signed: bool
) -> tuple[DeviceValue, DeviceValue]:
    magnitudes = magnitude_bits(values)
    scale_bits = jnp.max(magnitudes)
    scale = lax.bitcast_convert_type(scale_bits, jnp.float32)
    # A division by a broadcast float64 scalar: XLA CPU may turn it into a multiply by the
    # float64 reciprocal, which rounds twice. The float32 result is still the canonical one: the
    # exact quotient of two float32 values lies more than 2**-49 of its size from every float32
    # rounding midpoint, and the two float64 roundings move it by about 2**-52 of its size at
    # most. A quotient in the subnormal range selects the zero or the smallest code either way.
    denominator = jnp.where(scale_bits == 0, jnp.float64(1.0), float64_from_float32(scale))
    normalized = _optimization_barrier(
        float32_from_float64(float64_from_float32(values) / denominator)
    )
    nearest = _nearest_code(normalized, codebook)
    if signed:
        nearest = jnp.where(magnitudes == 0, jnp.uint8(_SIGNED_ZERO_CODE), nearest)
    zero_block_code = _SIGNED_ZERO_CODE if signed else _UNSIGNED_ZERO_CODE
    return jnp.where(scale_bits == 0, zero_block_code, nearest), scale


def _selected_mask(
    shape: tuple[int, ...], fixed_indices: tuple[int, ...], axis: int
) -> DeviceValue:
    offsets = jnp.arange(shape[0] * shape[1], dtype=jnp.int32)
    logical = offsets // shape[1] if axis == 0 else offsets % shape[1]
    selected = jnp.zeros((offsets.size,), dtype=jnp.bool_)
    for fixed_index in fixed_indices:
        selected |= logical == fixed_index
    return selected


def _reset_q8(
    operands: Q8ResetOperands,
    *,
    fixed_indices: tuple[int, ...],
    touched_blocks: tuple[int, ...],
    axis: int,
) -> tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue]:
    first_code, first_scale, second_code, second_scale, signed_codebook, unsigned_codebook = (
        operands
    )
    first = _decode_q8(first_code, first_scale, signed_codebook)
    second = _decode_q8(second_code, second_scale, unsigned_codebook)
    invalid = _q8_input_is_invalid(
        (first_code, first_scale, first),
        (second_code, second_scale, second),
    )
    selected = _selected_mask(first_code.shape, fixed_indices, axis)
    first = jnp.where(selected, jnp.float32(0.0), first)
    second = jnp.where(selected, jnp.float32(0.0), second)
    next_first_code = first_code.reshape((-1,))
    next_second_code = second_code.reshape((-1,))
    next_first_scale = first_scale
    next_second_scale = second_scale
    for block in touched_blocks:
        start = block * _Q8_BLOCK_SIZE
        stop = min(start + _Q8_BLOCK_SIZE, first.size)
        encoded_first, encoded_first_scale = _encode_block(
            first[start:stop],
            signed_codebook,
            signed=True,
        )
        encoded_second, encoded_second_scale = _encode_block(
            second[start:stop],
            unsigned_codebook,
            signed=False,
        )
        next_first_code = next_first_code.at[start:stop].set(encoded_first)
        next_second_code = next_second_code.at[start:stop].set(encoded_second)
        next_first_scale = next_first_scale.at[block].set(encoded_first_scale)
        next_second_scale = next_second_scale.at[block].set(encoded_second_scale)
    invalid |= _finite_status(first, second, next_first_scale, next_second_scale)
    invalid |= _reduce_any(second < jnp.float32(0.0))
    return (
        next_first_code.reshape(first_code.shape),
        next_first_scale,
        next_second_code.reshape(second_code.shape),
        next_second_scale,
        invalid,
    )


def reset_blockwise_q8_moments_row(
    operands: Q8ResetOperands,
    *,
    fixed_indices: tuple[int, ...],
    touched_blocks: tuple[int, ...],
) -> tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue]:
    """Reset selected rows and re-encode each touched block once."""

    return _reset_q8(
        operands,
        fixed_indices=fixed_indices,
        touched_blocks=touched_blocks,
        axis=0,
    )


def reset_blockwise_q8_moments_column(
    operands: Q8ResetOperands,
    *,
    fixed_indices: tuple[int, ...],
    touched_blocks: tuple[int, ...],
) -> tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue]:
    """Reset selected columns and re-encode each touched block once."""

    return _reset_q8(
        operands,
        fixed_indices=fixed_indices,
        touched_blocks=touched_blocks,
        axis=1,
    )


def reset_cohort_products(
    first_product: DeviceValue,
    second_product: DeviceValue,
    *,
    cohort_ordinals: tuple[int, ...],
) -> tuple[DeviceValue, DeviceValue, DeviceValue]:
    """Reset selected product entries to one without advancing root metadata."""

    invalid = _finite_status(first_product, second_product)
    invalid |= _reduce_any(
        (first_product < jnp.float32(0.0))
        | (first_product > jnp.float32(1.0))
        | (second_product < jnp.float32(0.0))
        | (second_product > jnp.float32(1.0))
        | ((first_product == jnp.float32(0.0)) & jnp.signbit(first_product))
        | ((second_product == jnp.float32(0.0)) & jnp.signbit(second_product))
    )
    indices = jnp.asarray(cohort_ordinals, dtype=jnp.int32)
    next_first = first_product.at[indices].set(jnp.float32(1.0))
    next_second = second_product.at[indices].set(jnp.float32(1.0))
    return next_first, next_second, invalid


__all__ = [
    "reset_binary32_moments_column",
    "reset_binary32_moments_row",
    "reset_blockwise_q8_moments_column",
    "reset_blockwise_q8_moments_row",
    "reset_cohort_products",
    "reset_parameter_column",
    "reset_parameter_row",
]
