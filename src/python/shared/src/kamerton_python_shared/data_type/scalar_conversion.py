"""One backend-free Python-family direct binary64 storage conversion mechanism."""

_BINARY64_FRACTION_MASK = 0x000F_FFFF_FFFF_FFFF
_BINARY64_EXPONENT_MASK = 0x7FF
_BINARY64_EXPONENT_BIAS = 1023
_MAXIMUM_UNSIGNED_64 = 0xFFFF_FFFF_FFFF_FFFF
_TARGET_EXPONENT_BIAS = 127
_TARGET_MAXIMUM_EXPONENT = 127
_TARGET_MINIMUM_NORMAL_EXPONENT = -126


def _require_binary64_bits(source_bits: int) -> int:
    if type(source_bits) is not int or not 0 <= source_bits <= _MAXIMUM_UNSIGNED_64:
        raise ValueError("source_bits must be an unsigned 64-bit integer")
    return source_bits


def _round_right_to_nearest_even(value: int, shift: int) -> int:
    quantum = 1 << shift
    quotient, remainder = divmod(value, quantum)
    midpoint = quantum >> 1
    return quotient + int(remainder > midpoint or (remainder == midpoint and quotient & 1))


def _convert(
    source_bits: int,
    fraction_bit_count: int,
    sign_mask: int,
    infinity: int,
    canonical_nan: int,
) -> int:
    source_bits = _require_binary64_bits(source_bits)
    sign = sign_mask if source_bits >> 63 else 0
    stored_exponent = (source_bits >> 52) & _BINARY64_EXPONENT_MASK
    fraction = source_bits & _BINARY64_FRACTION_MASK
    if stored_exponent == _BINARY64_EXPONENT_MASK:
        return sign | (infinity if fraction == 0 else canonical_nan)
    if stored_exponent == 0:
        return sign

    exponent = stored_exponent - _BINARY64_EXPONENT_BIAS
    significand = (1 << 52) | fraction
    magnitude: int
    if exponent > _TARGET_MAXIMUM_EXPONENT:
        magnitude = infinity
    elif exponent < _TARGET_MINIMUM_NORMAL_EXPONENT:
        if exponent < _TARGET_MINIMUM_NORMAL_EXPONENT - fraction_bit_count - 1:
            magnitude = 0
        else:
            shift = 52 + _TARGET_MINIMUM_NORMAL_EXPONENT - fraction_bit_count - exponent
            magnitude = _round_right_to_nearest_even(significand, shift)
    else:
        rounded = _round_right_to_nearest_even(significand, 52 - fraction_bit_count)
        hidden_bit = 1 << fraction_bit_count
        if rounded == hidden_bit << 1:
            exponent += 1
            rounded = hidden_bit
        if exponent > _TARGET_MAXIMUM_EXPONENT:
            magnitude = infinity
        else:
            magnitude = ((exponent + _TARGET_EXPONENT_BIAS) << fraction_bit_count) | (
                rounded & (hidden_bit - 1)
            )
    return sign | magnitude


def binary64_to_binary32_bits(source_bits: int) -> int:
    """Round exact binary64 bits once to IEEE binary32 storage bits."""
    return _convert(source_bits, 23, 0x8000_0000, 0x7F80_0000, 0x7FC0_0000)


def binary64_to_bfloat16_bits(source_bits: int) -> int:
    """Round exact binary64 bits once to bfloat16 storage bits."""
    return _convert(source_bits, 7, 0x8000, 0x7F80, 0x7FC0)


__all__ = ["binary64_to_bfloat16_bits", "binary64_to_binary32_bits"]
