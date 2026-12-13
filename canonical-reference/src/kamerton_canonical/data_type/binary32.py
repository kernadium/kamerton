"""Pinned high-precision binary32 support for canonical-reference numerics."""

import importlib
import struct
from dataclasses import dataclass
from typing import Final, Literal, Protocol, cast, final

type MpfTuple = tuple[int, int, int, int]
type _Operation = Literal["log", "divide", "square_root"]

_PINNED_MPMATH_VERSION: Final = "1.3.0"
_PRECISIONS: Final = (256, 512)
# Contract: mpmath's round-to-nearest-even, the only rounding the precision witnesses use.
_WITNESS_ROUNDING: Final = "n"
_BINARY32_FRACTION_BITS: Final = 23
_BINARY32_FRACTION_MASK: Final = (1 << _BINARY32_FRACTION_BITS) - 1
_BINARY32_IMPLICIT_BIT: Final = 1 << _BINARY32_FRACTION_BITS
_BINARY32_EXPONENT_MASK: Final = 0xFF
_BINARY32_EXPONENT_BIAS: Final = 127
_SUBNORMAL_SCALE_POWER: Final = 149


@final
@dataclass(frozen=True, slots=True)
class IeeeFloatFormat:
    """Bit-layout constants for exact rational-to-IEEE-754 RNE rounding."""

    fraction_bits: int
    exponent_bias: int
    minimum_normal_exponent: int
    maximum_normal_exponent: int
    subnormal_scale_power: int
    positive_infinity_bits: int
    sign_bit: int

    @property
    def implicit_bit(self) -> int:
        return 1 << self.fraction_bits

    @property
    def significand_carry(self) -> int:
        return 1 << (self.fraction_bits + 1)


BINARY32_FORMAT: Final = IeeeFloatFormat(
    fraction_bits=23,
    exponent_bias=127,
    minimum_normal_exponent=-126,
    maximum_normal_exponent=127,
    subnormal_scale_power=149,
    positive_infinity_bits=0x7F80_0000,
    sign_bit=1 << 31,
)
BINARY64_FORMAT: Final = IeeeFloatFormat(
    fraction_bits=52,
    exponent_bias=1023,
    minimum_normal_exponent=-1022,
    maximum_normal_exponent=1023,
    subnormal_scale_power=1074,
    positive_infinity_bits=0x7FF0_0000_0000_0000,
    sign_bit=1 << 63,
)


class MpfValue(Protocol):
    @property
    def _mpf_(self) -> MpfTuple: ...


class MpmathContext(Protocol):
    prec: int

    def mpf(self, value: object) -> MpfValue: ...

    def log(self, value: MpfValue) -> MpfValue: ...

    def exp(self, value: MpfValue) -> MpfValue: ...

    def sqrt(self, value: MpfValue) -> MpfValue: ...

    def fdiv(self, numerator: MpfValue, denominator: MpfValue) -> MpfValue: ...


class _MpmathTemplate(Protocol):
    def clone(self) -> MpmathContext: ...


class _MpmathModule(Protocol):
    __version__: str
    mp: _MpmathTemplate


mpmath = cast(_MpmathModule, importlib.import_module("mpmath"))


def require_pinned_mpmath() -> None:
    if mpmath.__version__ != _PINNED_MPMATH_VERSION:
        raise RuntimeError(f"canonical strict math requires mpmath {_PINNED_MPMATH_VERSION}")


def context(precision: int) -> MpmathContext:
    require_pinned_mpmath()
    context = mpmath.mp.clone()
    context.prec = precision
    return context


_WITNESS_CONTEXTS: Final[dict[int, MpmathContext]] = {}


def _witness_context(precision: int) -> MpmathContext:
    """Return this module's own context for one witness precision, made once and never changed.

    Making an mpmath context costs far more than one evaluation, so each precision keeps one.
    Every use checks that it still has its precision and round-to-nearest, the pair mpmath reads.
    """
    require_pinned_mpmath()
    shared = _WITNESS_CONTEXTS.get(precision)
    if shared is None:
        shared = _WITNESS_CONTEXTS.setdefault(precision, context(precision))
    if shared.prec != precision or getattr(shared, "_prec_rounding", None) != [
        precision,
        _WITNESS_ROUNDING,
    ]:
        raise RuntimeError("an mpmath witness context changed its precision or rounding")
    return shared


def binary32_from_bits(raw_bits: int) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<I", raw_bits))[0])


def _binary32_components(raw_bits: int) -> tuple[int, int, int]:
    sign = raw_bits >> 31
    exponent_field = (raw_bits >> _BINARY32_FRACTION_BITS) & _BINARY32_EXPONENT_MASK
    fraction = raw_bits & _BINARY32_FRACTION_MASK
    if exponent_field == 0:
        return sign, fraction, -_SUBNORMAL_SCALE_POWER
    return (
        sign,
        _BINARY32_IMPLICIT_BIT | fraction,
        exponent_field - _BINARY32_EXPONENT_BIAS - _BINARY32_FRACTION_BITS,
    )


def _mpf_from_binary32(context: MpmathContext, raw_bits: int) -> MpfValue:
    sign, significand, exponent = _binary32_components(raw_bits)
    return context.mpf((sign, significand, exponent, significand.bit_length()))


def round_scaled_ratio_to_even(numerator: int, denominator: int, power: int) -> int:
    """Round (numerator / denominator) * 2**power to the nearest even integer."""
    if (
        type(numerator) is not int
        or type(denominator) is not int
        or type(power) is not int
        or numerator < 0
        or denominator <= 0
    ):
        raise ValueError("scaled ratio requires nonnegative numerator and positive denominator")
    if power >= 0:
        numerator <<= power
    else:
        denominator <<= -power
    quotient, remainder = divmod(numerator, denominator)
    doubled_remainder = remainder << 1
    if doubled_remainder > denominator or (doubled_remainder == denominator and quotient & 1):
        quotient += 1
    return quotient


def floor_log2_ratio(numerator: int, denominator: int) -> int:
    """Return floor(log2(numerator / denominator)) for positive integers."""
    if (
        type(numerator) is not int
        or type(denominator) is not int
        or numerator <= 0
        or denominator <= 0
    ):
        raise ValueError("floor_log2_ratio requires positive integer operands")
    exponent = numerator.bit_length() - denominator.bit_length()
    if exponent >= 0:
        return exponent - int(numerator < denominator << exponent)
    return exponent - int(numerator << -exponent < denominator)


def round_ratio_to_ieee_bits(
    numerator: int,
    denominator: int,
    float_format: IeeeFloatFormat,
    *,
    negative_zero: bool = False,
) -> int:
    """Round an exact finite signed rational directly to IEEE-754 RNE bit encoding."""
    if type(numerator) is not int or type(denominator) is not int or denominator == 0:
        raise ValueError("rational rounding requires integer operands with nonzero denominator")
    if denominator < 0:
        numerator = -numerator
        denominator = -denominator
    negative = numerator < 0 or (numerator == 0 and negative_zero)
    magnitude = abs(numerator)
    if magnitude == 0:
        magnitude_bits = 0
    else:
        exponent = floor_log2_ratio(magnitude, denominator)
        if exponent < float_format.minimum_normal_exponent:
            magnitude_bits = round_scaled_ratio_to_even(
                magnitude, denominator, float_format.subnormal_scale_power
            )
        elif exponent > float_format.maximum_normal_exponent:
            magnitude_bits = float_format.positive_infinity_bits
        else:
            significand = round_scaled_ratio_to_even(
                magnitude, denominator, float_format.fraction_bits - exponent
            )
            carry = significand // float_format.significand_carry
            exponent += carry
            significand >>= carry
            if exponent > float_format.maximum_normal_exponent:
                magnitude_bits = float_format.positive_infinity_bits
            else:
                biased_exponent = exponent + float_format.exponent_bias
                magnitude_bits = (biased_exponent << float_format.fraction_bits) | (
                    significand - float_format.implicit_bit
                )
    return magnitude_bits | (float_format.sign_bit if negative else 0)


def _round_ratio_to_binary32_bits(
    numerator: int, denominator: int, *, negative_zero: bool = False
) -> int:
    return round_ratio_to_ieee_bits(
        numerator, denominator, BINARY32_FORMAT, negative_zero=negative_zero
    )


def mpf_to_ieee_bits(value: MpfValue, float_format: IeeeFloatFormat) -> int:
    """Round one finite mpmath float directly to the selected IEEE-754 RNE bit pattern."""
    sign, significand, exponent, bit_count = value._mpf_
    if (
        sign not in (0, 1)
        or significand < 0
        or bit_count < 0
        or (significand == 0 and (exponent != 0 or bit_count != 0))
    ):
        raise ValueError("mpf_to_ieee_bits requires a finite mpmath value")
    numerator = -significand if sign else significand
    negative_zero = significand == 0 and bool(sign)
    if exponent >= 0:
        return round_ratio_to_ieee_bits(
            numerator << exponent, 1, float_format, negative_zero=negative_zero
        )
    return round_ratio_to_ieee_bits(
        numerator, 1 << -exponent, float_format, negative_zero=negative_zero
    )


def mpf_to_binary32_bits(value: MpfValue) -> int:
    return mpf_to_ieee_bits(value, BINARY32_FORMAT)


def _evaluate_bits(operation: _Operation, operands: tuple[int, ...], precision: int) -> int:
    current_context = _witness_context(precision)
    values = tuple(_mpf_from_binary32(current_context, raw_bits) for raw_bits in operands)
    match operation:
        case "log":
            result = current_context.log(values[0])
        case "divide":
            result = current_context.fdiv(values[0], values[1])
        case "square_root":
            result = current_context.sqrt(values[0])
    return mpf_to_binary32_bits(result)


def stable_operation_bits(operation: _Operation, operands: tuple[int, ...]) -> int:
    low = _evaluate_bits(operation, operands, _PRECISIONS[0])
    high = _evaluate_bits(operation, operands, _PRECISIONS[1])
    if low != high:
        raise RuntimeError("mpmath precision witnesses disagree at binary32 rounding")
    return low


def _inverse_square_root_bits(value: int, precision: int) -> int:
    current_context = _witness_context(precision)
    source = current_context.mpf(value)
    result = current_context.fdiv(current_context.mpf(1), current_context.sqrt(source))
    return mpf_to_binary32_bits(result)


def stable_inverse_square_root_bits(value: int) -> int:
    low = _inverse_square_root_bits(value, _PRECISIONS[0])
    high = _inverse_square_root_bits(value, _PRECISIONS[1])
    if low != high:
        raise RuntimeError("mpmath precision witnesses disagree at binary32 rounding")
    return low


def multiply_binary32_bits(left_bits: int, right_bits: int) -> int:
    left_sign, left_significand, left_exponent = _binary32_components(left_bits)
    right_sign, right_significand, right_exponent = _binary32_components(right_bits)
    numerator = left_significand * right_significand
    if left_sign != right_sign:
        numerator = -numerator
    exponent = left_exponent + right_exponent
    if exponent >= 0:
        return _round_ratio_to_binary32_bits(numerator << exponent, 1)
    return _round_ratio_to_binary32_bits(numerator, 1 << -exponent)


_BINARY32_WORD_MASK: Final = 0xFFFF_FFFF


def fused_multiply_add_binary32_bits(left_bits: int, right_bits: int, addend_bits: int) -> int:
    """Round one finite exact binary32 product-plus-addend once, without binary64."""
    operands = (left_bits, right_bits, addend_bits)
    for raw in operands:
        if type(raw) is not int or not 0 <= raw <= _BINARY32_WORD_MASK:
            raise ValueError("binary32 fused operands must be unsigned 32-bit words")
        if (raw >> _BINARY32_FRACTION_BITS) & _BINARY32_EXPONENT_MASK == _BINARY32_EXPONENT_MASK:
            raise ValueError("binary32 fused operands must be finite")
    left_sign, left_significand, left_exponent = _binary32_components(left_bits)
    right_sign, right_significand, right_exponent = _binary32_components(right_bits)
    addend_sign, addend_significand, addend_exponent = _binary32_components(addend_bits)
    product_sign = left_sign ^ right_sign
    product = left_significand * right_significand
    product_exponent = left_exponent + right_exponent
    common_exponent = min(product_exponent, addend_exponent)
    product <<= product_exponent - common_exponent
    addend = addend_significand << (addend_exponent - common_exponent)
    numerator = (-product if product_sign else product) + (-addend if addend_sign else addend)
    negative_zero = product == addend == 0 and bool(product_sign and addend_sign)
    if common_exponent >= 0:
        return _round_ratio_to_binary32_bits(
            numerator << common_exponent, 1, negative_zero=negative_zero
        )
    return _round_ratio_to_binary32_bits(
        numerator, 1 << -common_exponent, negative_zero=negative_zero
    )


__all__ = [
    "BINARY32_FORMAT",
    "BINARY64_FORMAT",
    "IeeeFloatFormat",
    "MpfValue",
    "MpmathContext",
    "binary32_from_bits",
    "context",
    "floor_log2_ratio",
    "fused_multiply_add_binary32_bits",
    "mpf_to_binary32_bits",
    "mpf_to_ieee_bits",
    "multiply_binary32_bits",
    "require_pinned_mpmath",
    "round_ratio_to_ieee_bits",
    "round_scaled_ratio_to_even",
    "stable_inverse_square_root_bits",
    "stable_operation_bits",
]
