"""Project-owned JAX formulas for one request-local cohort-selective python_jax AdamW step."""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
from jax import lax

from .codebook_data import SIGNED_CODEBOOK_WORDS, UNSIGNED_CODEBOOK_WORDS

type DeviceValue = Any
type UpdateOperands = tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue]
type UpdateProducts = tuple[DeviceValue, DeviceValue] | tuple[DeviceValue, DeviceValue, DeviceValue]
type UpdateScalars = tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue]
type CohortAddress = tuple[int, int, int, bool]

_optimization_barrier: Callable[[DeviceValue], DeviceValue] = lax.optimization_barrier
_Q8_BLOCK_SIZE = 256  # contract: OPT-STATE-001 256-value q8 block; not a hardware value.
_Q8_ENDPOINT_CODE = 255
_SIGNED_ZERO_CODE = 127
_UNSIGNED_ZERO_CODE = 0
_COHORT_PRODUCTS_WITH_ACTIVITY = 3  # Two product arrays plus request-local activity metadata.


# Bit-exact float32 steps for the q8 codec on routes that flush subnormal floats.
#
# The XLA CPU runtime runs every program with flush-to-zero and denormals-are-zero: a subnormal
# float32 input reads as zero, and a subnormal result is written as zero. The q8 codec must still
# match the canonical codec bit for bit, so its range-sensitive steps go through the integer bits:
#
# - a float32 widens to float64 through its sign, exponent and mantissa;
# - float64 holds every float32 value, and every product and quotient the codec forms, without a
#   subnormal, so its arithmetic is unaffected by the flush;
# - a float64 narrows to float32 with the subnormal range rounded half to even in integers.
#
# Compiled code that uses these steps requires 64-bit types (``jax.enable_x64``).
_SIGN_BIT = 0x8000_0000
_MAGNITUDE_MASK = 0x7FFF_FFFF
_MANTISSA_MASK = 0x007F_FFFF
_EXPONENT_MASK = 0xFF
_MANTISSA_BITS = 23
_IMPLICIT_BIT = 1 << _MANTISSA_BITS
_SMALLEST_NORMAL_BITS = _IMPLICIT_BIT  # exponent field 1, mantissa 0: 2**-126; below it, subnormal
_FLOAT32_EXPONENT_BIAS_AND_MANTISSA = 150  # value = significand * 2**(max(exponent, 1) - 150)
_FLOAT64_EXPONENT_BIAS = 1023
_FLOAT64_MANTISSA_BITS = 52
_SMALLEST_NORMAL_FLOAT32 = 2.0**-126
_SUBNORMAL_STEPS_PER_UNIT = 2.0**149  # one step of the float32 subnormal grid is 2**-149


def magnitude_bits(values: DeviceValue) -> DeviceValue:
    """The float32 bits without the sign: their unsigned order is the order of magnitudes."""

    return lax.bitcast_convert_type(values, jnp.uint32) & jnp.uint32(_MAGNITUDE_MASK)


def float64_from_float32(values: DeviceValue) -> DeviceValue:
    """Widen exactly; a subnormal keeps its value, where a hardware conversion reads zero."""

    bits = lax.bitcast_convert_type(values, jnp.uint32).astype(jnp.int64)
    exponent = (bits >> _MANTISSA_BITS) & _EXPONENT_MASK
    mantissa = bits & _MANTISSA_MASK
    significand = jnp.where(exponent == 0, mantissa, mantissa | _IMPLICIT_BIT)
    power = jnp.maximum(exponent, 1) - _FLOAT32_EXPONENT_BIAS_AND_MANTISSA
    power_of_two = lax.bitcast_convert_type(
        (power + _FLOAT64_EXPONENT_BIAS) << _FLOAT64_MANTISSA_BITS, jnp.float64
    )
    magnitude = significand.astype(jnp.float64) * power_of_two
    widened = jnp.where((bits & _SIGN_BIT) != 0, -magnitude, magnitude)
    # Infinities and NaNs are no subnormals; the hardware conversion keeps them.
    return jnp.where(exponent == _EXPONENT_MASK, values.astype(jnp.float64), widened)


def float32_from_float64(values: DeviceValue) -> DeviceValue:
    """Round to the nearest float32, ties to even, the subnormal range included."""

    magnitude = jnp.abs(values)
    subnormal_steps = jnp.round(magnitude * _SUBNORMAL_STEPS_PER_UNIT).astype(jnp.uint32)
    sign = jnp.where(jnp.signbit(values), jnp.uint32(_SIGN_BIT), jnp.uint32(0))
    small = lax.bitcast_convert_type(subnormal_steps | sign, jnp.float32)
    return jnp.where(magnitude < _SMALLEST_NORMAL_FLOAT32, small, values.astype(jnp.float32))


def flushes_subnormal_floats(platform: str) -> bool:
    """Whether programs on this JAX platform read and write float32 subnormals as zero.

    The XLA CPU runtime does, for every program; the ROCm GPU route keeps IEEE subnormals and
    rounds a gathered float32 division once, so it needs no float64 steps.
    """

    return platform == "cpu"


_MAX_INT32_FLAG_SUM = (1 << 31) - 1


def _any_along_last_axis(mask: DeviceValue) -> DeviceValue:
    axis_size = int(mask.shape[-1])
    if axis_size > _MAX_INT32_FLAG_SUM:
        raise ValueError(
            "int32 status reduction requires fewer than 2^31 flags per accumulator, "
            f"got {axis_size}"
        )
    return jnp.sum(mask.astype(jnp.int32), axis=-1, dtype=jnp.int32) != 0


def _reduce_any(mask: DeviceValue) -> DeviceValue:
    reduced = jnp.asarray(mask, dtype=jnp.bool_)
    while reduced.ndim >= 1:
        reduced = _any_along_last_axis(reduced)
    return reduced


def _finite_status(*values: DeviceValue) -> DeviceValue:
    first_shape = values[0].shape
    if all(value.shape == first_shape for value in values[1:]):
        nonfinite = ~jnp.isfinite(values[0])
        for value in values[1:]:
            nonfinite = nonfinite | ~jnp.isfinite(value)
        return _reduce_any(nonfinite)
    invalid = _reduce_any(~jnp.isfinite(values[0]))
    for value in values[1:]:
        invalid = invalid | _reduce_any(~jnp.isfinite(value))
    return invalid


def _negative_zero(value: DeviceValue) -> DeviceValue:
    return (value == jnp.float32(0.0)) & jnp.signbit(value)


def _codebook_value(code: DeviceValue, *, signed: bool) -> DeviceValue:
    """Gather exact signed/positive-entry unsigned bytes, never an approximate reconstruction."""

    words = SIGNED_CODEBOOK_WORDS if signed else UNSIGNED_CODEBOOK_WORDS
    table = lax.bitcast_convert_type(jnp.asarray(words, dtype=jnp.uint32), jnp.float32)
    return table[code.astype(jnp.int32)]


def _nearest_code(normalized: DeviceValue, *, signed: bool) -> DeviceValue:
    """Select the closer code, choosing the lower code on a tie.

    Trace with x64 enabled: rounding the two distances to float32 can turn a near tie
    into an exact tie and select the wrong code. The step adapter sets this locally.
    """

    # A quotient below the smallest normal float32 may read as zero here; it selects the same
    # code, because no codebook entry is nearer to it than zero or the smallest positive entry.
    lower = jnp.zeros(normalized.shape, dtype=jnp.int32)
    upper = jnp.full(normalized.shape, 255, dtype=jnp.int32)
    for _search_round in range(8):
        middle = (lower + upper) // 2
        move_right = _codebook_value(middle, signed=signed) < normalized
        lower = jnp.where(move_right, middle + 1, lower)
        upper = jnp.where(move_right, upper, middle)
    upper_code = lower
    lower_code = jnp.maximum(0, upper_code - 1)
    normalized_f64 = normalized.astype(jnp.float64)
    lower_value = _codebook_value(lower_code, signed=signed).astype(jnp.float64)
    upper_value = _codebook_value(upper_code, signed=signed).astype(jnp.float64)
    nearest = jnp.where(
        jnp.abs(normalized_f64 - lower_value) <= jnp.abs(upper_value - normalized_f64),
        lower_code,
        upper_code,
    )
    return nearest.astype(jnp.uint8)


def _decode_q8(
    code: DeviceValue, scale: DeviceValue, *, signed: bool, exact_float32: bool = True
) -> DeviceValue:
    flat_code = code.reshape((-1,))
    blocks = jnp.arange(flat_code.size, dtype=jnp.int32) // _Q8_BLOCK_SIZE
    entries = _codebook_value(flat_code, signed=signed)
    if exact_float32:
        decoded = float32_from_float64(
            float64_from_float32(scale)[blocks] * float64_from_float32(entries)
        )
    else:
        decoded = scale[blocks] * entries
    return _optimization_barrier(jnp.asarray(decoded, dtype=jnp.float32))


def _q8_input_status(
    first_storage: tuple[DeviceValue, DeviceValue, DeviceValue],
    second_storage: tuple[DeviceValue, DeviceValue, DeviceValue],
) -> DeviceValue:
    first_code, first_scale, first = first_storage
    second_code, second_scale, second = second_storage
    element_count = first_code.size
    padded_count = first_scale.size * _Q8_BLOCK_SIZE
    mask = (jnp.arange(padded_count, dtype=jnp.int32) < element_count).reshape((-1, _Q8_BLOCK_SIZE))
    first_blocks = jnp.pad(
        first_code.reshape((-1,)),
        (0, padded_count - element_count),
        constant_values=_SIGNED_ZERO_CODE,
    ).reshape((-1, _Q8_BLOCK_SIZE))
    second_blocks = jnp.pad(
        second_code.reshape((-1,)),
        (0, padded_count - element_count),
        constant_values=_UNSIGNED_ZERO_CODE,
    ).reshape((-1, _Q8_BLOCK_SIZE))
    first_endpoint = _any_along_last_axis(
        ((first_blocks == 0) | (first_blocks == _Q8_ENDPOINT_CODE)) & mask
    )
    second_endpoint = _any_along_last_axis((second_blocks == _Q8_ENDPOINT_CODE) & mask)
    invalid_first = jnp.where(
        magnitude_bits(first_scale) == 0,
        _any_along_last_axis((first_blocks != _SIGNED_ZERO_CODE) & mask),
        ~first_endpoint,
    )
    invalid_second = jnp.where(
        magnitude_bits(second_scale) == 0,
        _any_along_last_axis((second_blocks != _UNSIGNED_ZERO_CODE) & mask),
        ~second_endpoint,
    )
    invalid_scale = (
        ~jnp.isfinite(first_scale)
        | ~jnp.isfinite(second_scale)
        | (first_scale < 0.0)
        | (second_scale < 0.0)
        | _negative_zero(first_scale)
        | _negative_zero(second_scale)
    )
    return (
        _reduce_any(invalid_scale | invalid_first | invalid_second)
        | _finite_status(first, second)
        | _reduce_any(second < 0.0)
    )


def _float32_quotient(numerator: DeviceValue, divisor: DeviceValue) -> DeviceValue:
    """One IEEE float32 division per element: exact for operands that hold no subnormal."""

    return numerator / divisor


def _exact_quotient(numerator: DeviceValue, divisor: DeviceValue) -> DeviceValue:
    """The same quotient where a subnormal operand would read as zero on a flushing route."""

    return float32_from_float64(float64_from_float32(numerator) / float64_from_float32(divisor))


def _encode_q8(
    values: DeviceValue,
    *,
    signed: bool,
    exact_float32: bool = True,
) -> tuple[DeviceValue, DeviceValue]:
    flat = values.reshape((-1,))
    block_count = (flat.size + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
    padded = jnp.pad(flat, (0, block_count * _Q8_BLOCK_SIZE - flat.size)).reshape(
        (block_count, _Q8_BLOCK_SIZE)
    )
    magnitudes = magnitude_bits(padded)
    scale_bits = jnp.max(magnitudes, axis=1)
    scale = lax.bitcast_convert_type(scale_bits, jnp.float32)
    # One divisor per element, gathered: XLA rewrites a division by a broadcast divisor into a
    # multiply by its reciprocal, which rounds twice, where the canonical quotient rounds once.
    divisor = jnp.where(scale_bits == 0, jnp.float32(1.0), scale)[
        jnp.arange(padded.size, dtype=jnp.int32) // _Q8_BLOCK_SIZE
    ].reshape(padded.shape)
    if exact_float32:
        has_subnormal = _reduce_any((magnitudes != 0) & (magnitudes < _SMALLEST_NORMAL_BITS))
        quotient = lax.cond(has_subnormal, _exact_quotient, _float32_quotient, padded, divisor)
    else:
        quotient = _float32_quotient(padded, divisor)
    normalized = _optimization_barrier(quotient)
    nearest = _nearest_code(normalized, signed=signed)
    if signed:
        nearest = jnp.where(magnitudes == 0, jnp.uint8(_SIGNED_ZERO_CODE), nearest)
    zero_code = _SIGNED_ZERO_CODE if signed else _UNSIGNED_ZERO_CODE
    encoded = jnp.where(scale_bits[:, None] == 0, zero_code, nearest)
    return encoded.reshape((-1,))[: flat.size].reshape(values.shape), scale


def advance_all_cohort_products(
    first_product: DeviceValue,
    second_product: DeviceValue,
    beta_one: DeviceValue,
    beta_two: DeviceValue,
    cohort_activity: DeviceValue = None,
) -> tuple[DeviceValue, DeviceValue, DeviceValue]:
    """Advance active numeric cohort ages through the retained closed program identity."""

    next_first = jnp.asarray(first_product * beta_one, dtype=jnp.float32)
    next_second = jnp.asarray(second_product * beta_two, dtype=jnp.float32)
    if cohort_activity is not None:
        next_first = jnp.where(cohort_activity != 0, next_first, first_product)
        next_second = jnp.where(cohort_activity != 0, next_second, second_product)
    invalid = _finite_status(first_product, second_product, next_first, next_second)
    invalid |= _reduce_any(
        (first_product < 0.0)
        | (first_product > 1.0)
        | (second_product < 0.0)
        | (second_product > 1.0)
        | _negative_zero(first_product)
        | _negative_zero(second_product)
    )
    return next_first, next_second, invalid


def _adamw_update(
    operands: UpdateOperands,
    products: UpdateProducts,
    scalars: UpdateScalars,
    active: DeviceValue = None,
    *,
    apply_weight_decay: bool,
) -> tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue]:
    parameter, gradient, first, second = operands
    first_product, second_product = products[:2]
    original_inputs = operands
    if active is None:
        active = jnp.ones(parameter.shape, dtype=jnp.bool_)
    # Frozen fresh products legitimately equal one. Do not evaluate zero-denominator
    # correction or overflow-prone arithmetic for their untouched element slices.
    parameter, gradient, first, second = tuple(
        jnp.where(active, value, jnp.float32(0.0)) for value in operands
    )
    first_denominator = jnp.where(active, 1.0 - first_product, jnp.float32(1.0))
    second_denominator = jnp.where(active, 1.0 - second_product, jnp.float32(1.0))
    learning_rate, beta_one, beta_two, optimizer_epsilon, weight_decay = scalars
    # OPT-STATE-001: m'=beta1*m+(1-beta1)*g; v'=beta2*v+(1-beta2)*g^2.
    # OPT-AGE-001: mhat=m'/(1-p1'), vhat=v'/(1-p2') on active cohorts only.
    # AdamW: w'=w*(1-lr*decay)-lr*mhat/(sqrt(vhat)+epsilon).
    next_first = jnp.asarray(beta_one * first + (1.0 - beta_one) * gradient, dtype=jnp.float32)
    gradient_square = jnp.asarray(gradient * gradient, dtype=jnp.float32)
    next_second = jnp.asarray(
        beta_two * second + (1.0 - beta_two) * gradient_square,
        dtype=jnp.float32,
    )
    corrected_first = jnp.asarray(next_first / first_denominator, dtype=jnp.float32)
    corrected_second = jnp.asarray(next_second / second_denominator, dtype=jnp.float32)
    root_second = jnp.asarray(jnp.sqrt(corrected_second), dtype=jnp.float32)
    adaptive = jnp.asarray(corrected_first / (root_second + optimizer_epsilon), dtype=jnp.float32)
    decay = 1.0 - learning_rate * weight_decay if apply_weight_decay else 1.0
    next_parameter = jnp.asarray(parameter * decay - learning_rate * adaptive, dtype=jnp.float32)
    invalid = _finite_status(
        *original_inputs,
        first_product,
        second_product,
        next_first,
        gradient_square,
        next_second,
        corrected_first,
        corrected_second,
        root_second,
        adaptive,
        next_parameter,
    )
    invalid |= _reduce_any(
        (original_inputs[3] < 0.0)
        | (next_second < 0.0)
        | (first_product < 0.0)
        | (first_product > 1.0)
        | (active & (first_product == 1.0))
        | (second_product < 0.0)
        | (second_product > 1.0)
        | (active & (second_product == 1.0))
        | _negative_zero(first_product)
        | _negative_zero(second_product)
    )
    return (
        jnp.where(active, next_parameter, original_inputs[0]),
        jnp.where(active, next_first, original_inputs[2]),
        jnp.where(active, next_second, original_inputs[3]),
        invalid,
    )


def adamw32_parameter(
    operands: tuple[DeviceValue, ...],
    products: UpdateProducts,
    scalars: UpdateScalars,
    *,
    cohort_address: CohortAddress,
    apply_weight_decay: bool,
) -> tuple[DeviceValue, DeviceValue, DeviceValue, DeviceValue]:
    """Apply one resident fp32 AdamW parameter transition."""

    parameter, gradient, first, second = operands
    first_products, second_products = products[:2]
    cohort_activity = products[-1] if len(products) == _COHORT_PRODUCTS_WITH_ACTIVITY else None
    cohort_base, cohort_divisor, cohort_modulus, cohort_by_modulus = cohort_address
    offsets = jnp.arange(parameter.size, dtype=jnp.int32)
    relative = offsets % cohort_modulus if cohort_by_modulus else offsets // cohort_divisor
    cohorts = cohort_base + relative
    next_parameter, next_first, next_second, invalid = _adamw_update(
        (
            parameter.reshape((-1,)),
            gradient.reshape((-1,)),
            first.reshape((-1,)),
            second.reshape((-1,)),
        ),
        (first_products[cohorts], second_products[cohorts]),
        scalars,
        None if cohort_activity is None else cohort_activity[cohorts] != 0,
        apply_weight_decay=apply_weight_decay,
    )
    return (
        next_parameter.reshape(parameter.shape),
        next_first.reshape(first.shape),
        next_second.reshape(second.shape),
        invalid,
    )


type HybridOutputs = tuple[
    DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue, DeviceValue
]
type HybridProgram = Callable[..., HybridOutputs]


def _hybrid_program(*, exact_float32: bool) -> HybridProgram:
    """The q8 update program; ``exact_float32`` for a route that flushes subnormal floats."""

    def hybrid_blockwise_parameter(
        operands: tuple[DeviceValue, ...],
        products: UpdateProducts,
        scalars: UpdateScalars,
        *,
        cohort_address: CohortAddress,
        apply_weight_decay: bool,
    ) -> HybridOutputs:
        """Decode, update, and exactly re-encode one resident q8 moment pair."""

        parameter, gradient, first_code, first_scale, second_code, second_scale = operands
        first_products, second_products = products[:2]
        cohort_activity = products[-1] if len(products) == _COHORT_PRODUCTS_WITH_ACTIVITY else None
        cohort_base, cohort_divisor, cohort_modulus, cohort_by_modulus = cohort_address
        first = _decode_q8(first_code, first_scale, signed=True, exact_float32=exact_float32)
        second = _decode_q8(second_code, second_scale, signed=False, exact_float32=exact_float32)
        invalid_q8 = _q8_input_status(
            (first_code, first_scale, first),
            (second_code, second_scale, second),
        )
        offsets = jnp.arange(parameter.size, dtype=jnp.int32)
        relative = offsets % cohort_modulus if cohort_by_modulus else offsets // cohort_divisor
        cohorts = cohort_base + relative
        active = None if cohort_activity is None else cohort_activity[cohorts] != 0
        updated = _adamw_update(
            (parameter.reshape((-1,)), gradient.reshape((-1,)), first, second),
            (first_products[cohorts], second_products[cohorts]),
            scalars,
            active,
            apply_weight_decay=apply_weight_decay,
        )
        next_parameter, next_first, next_second, invalid_update = updated
        next_first = _optimization_barrier(next_first)
        next_second = _optimization_barrier(next_second)
        next_first_code, next_first_scale = _encode_q8(
            next_first, signed=True, exact_float32=exact_float32
        )
        next_second_code, next_second_scale = _encode_q8(
            next_second, signed=False, exact_float32=exact_float32
        )
        if active is not None:
            next_first_code, next_first_scale = _retain_frozen_q8_blocks(
                active, first_code, first_scale, next_first_code, next_first_scale
            )
            next_second_code, next_second_scale = _retain_frozen_q8_blocks(
                active, second_code, second_scale, next_second_code, next_second_scale
            )
        return (
            next_parameter.reshape(parameter.shape),
            next_first_code.reshape(first_code.shape),
            next_first_scale,
            next_second_code.reshape(second_code.shape),
            next_second_scale,
            invalid_q8 | invalid_update,
        )

    return hybrid_blockwise_parameter


hybrid_blockwise_parameter = _hybrid_program(exact_float32=True)
hybrid_blockwise_parameter_on_ieee_route = _hybrid_program(exact_float32=False)


def _retain_frozen_q8_blocks(
    active: DeviceValue,
    old_code: DeviceValue,
    old_scale: DeviceValue,
    next_code: DeviceValue,
    next_scale: DeviceValue,
) -> tuple[DeviceValue, DeviceValue]:
    # OPT-STATE-001: any active element re-encodes its shared block, including frozen
    # decoded moments in that block; completely inactive blocks retain exact bytes.
    padded = jnp.pad(active, (0, old_scale.size * _Q8_BLOCK_SIZE - active.size))
    block_active = _any_along_last_axis(padded.reshape((-1, _Q8_BLOCK_SIZE)))
    blocks = jnp.arange(active.size, dtype=jnp.int32) // _Q8_BLOCK_SIZE
    return (
        jnp.where(block_active[blocks], next_code.reshape((-1,)), old_code.reshape((-1,))),
        jnp.where(block_active, next_scale, old_scale),
    )


__all__ = [
    "adamw32_parameter",
    "advance_all_cohort_products",
    "float32_from_float64",
    "float64_from_float32",
    "flushes_subnormal_floats",
    "hybrid_blockwise_parameter",
    "magnitude_bits",
]
