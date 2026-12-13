"""Number-format facts decoded exactly from each format's bit layout, never typed in.

Every count, range end, step and "next value after 1" on the number pages comes from here: the
layouts below (sign, exponent and fraction widths, bias and the rule for the special patterns)
are decoded with rational arithmetic. Which formats the engines compute in is read from
PROTOCOL-001 (its data-type denominator), so a format's status follows the decision file.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cache

# Patterns are enumerated one by one up to this width; wider formats are counted per exponent
# field with the same decode rule, which is exact because the rule only depends on the
# exponent field and on whether the fraction is zero or all ones.
ENUMERATION_LIMIT_BITS = 16
_EXAMPLES = ("3.14159", "70000")
_HALF = Fraction(1, 2)


@dataclass(frozen=True)
class FloatFormat:
    """1 sign bit, exponent and fraction widths, a bias and the rule for the special patterns.

    "ieee": the all-ones exponent is infinity (fraction 0) or NaN; "fn": no infinity, only the
    all-ones pattern is NaN (OCP E4M3FN); "fnuz": no infinity or negative zero, and the
    negative-zero pattern is the only NaN.
    """

    key: str
    name: str
    exponent_bits: int
    fraction_bits: int
    bias: int
    rule: str

    @property
    def bits(self) -> int:
        return 1 + self.exponent_bits + self.fraction_bits


@dataclass(frozen=True)
class IntFormat:
    key: str
    name: str
    bits: int


FLOATS = (
    FloatFormat("fp32", "FP32", 8, 23, 127, "ieee"),
    FloatFormat("bf16", "BF16", 8, 7, 127, "ieee"),
    FloatFormat("fp16", "FP16", 5, 10, 15, "ieee"),
    FloatFormat("e4m3fn", "FP8 E4M3FN", 4, 3, 7, "fn"),
    FloatFormat("e5m2", "FP8 E5M2", 5, 2, 15, "ieee"),
    FloatFormat("e4m3fnuz", "FP8 E4M3FNUZ", 4, 3, 8, "fnuz"),
    FloatFormat("e5m2fnuz", "FP8 E5M2FNUZ", 5, 2, 16, "fnuz"),
    FloatFormat("tf32", "TF32", 8, 10, 127, "ieee"),
)
INTS = (IntFormat("int8", "INT8", 8), IntFormat("int4", "INT4", 4))
MAIN = ("fp32", "bf16", "fp16", "e4m3fn", "e5m2", "int8", "int4")
_GRIDS = ("tf32",)  # a rounding grid some hardware computes on, never a stored type here
_BY_KEY: dict[str, FloatFormat | IntFormat] = {fmt.key: fmt for fmt in (*FLOATS, *INTS)}


def _pow2(exponent: int) -> Fraction:
    return Fraction(1 << exponent) if exponent >= 0 else Fraction(1, 1 << -exponent)


def decode(fmt: FloatFormat, pattern: int) -> Fraction | str:
    """Exact value of one bit pattern: a Fraction, or "nan", "+inf", "-inf"."""
    fraction = pattern & ((1 << fmt.fraction_bits) - 1)
    exponent = (pattern >> fmt.fraction_bits) & ((1 << fmt.exponent_bits) - 1)
    sign = pattern >> (fmt.fraction_bits + fmt.exponent_bits)
    all_ones = (1 << fmt.exponent_bits) - 1
    if fmt.rule == "ieee" and exponent == all_ones:
        return "nan" if fraction else ("-inf" if sign else "+inf")
    if fmt.rule == "fn" and exponent == all_ones and fraction == (1 << fmt.fraction_bits) - 1:
        return "nan"
    if fmt.rule == "fnuz" and sign and exponent == 0 and fraction == 0:
        return "nan"
    significand = Fraction(fraction, 1 << fmt.fraction_bits)
    if exponent == 0:  # zero and subnormals: no implicit leading 1, exponent 1 - bias
        magnitude = significand * _pow2(1 - fmt.bias)
    else:
        magnitude = (1 + significand) * _pow2(exponent - fmt.bias)
    return -magnitude if sign else magnitude


def _special_count(fmt: FloatFormat) -> tuple[int, int, int]:
    """(NaN patterns, infinity patterns, zero patterns) from the decode rule."""
    if fmt.rule == "ieee":
        return 2 * ((1 << fmt.fraction_bits) - 1), 2, 2
    if fmt.rule == "fn":
        return 2, 0, 2
    return 1, 0, 1


@cache
def finite_values(key: str) -> tuple[Fraction, ...]:
    """Every distinct finite value, sorted (formats narrow enough to enumerate only)."""
    fmt = _BY_KEY[key]
    if not isinstance(fmt, FloatFormat) or fmt.bits > ENUMERATION_LIMIT_BITS:
        raise ValueError(f"{key}: too wide to enumerate")
    values = {decode(fmt, pattern) for pattern in range(1 << fmt.bits)}
    return tuple(sorted(value for value in values if isinstance(value, Fraction)))


def _largest_pattern(fmt: FloatFormat) -> int:
    width, fraction = fmt.exponent_bits, fmt.fraction_bits
    if fmt.rule == "ieee":
        return (((1 << width) - 2) << fraction) | ((1 << fraction) - 1)
    if fmt.rule == "fn":
        return (((1 << width) - 1) << fraction) | ((1 << fraction) - 2)
    return (((1 << width) - 1) << fraction) | ((1 << fraction) - 1)


def decimal_string(value: Fraction) -> str:
    """Exact decimal expansion of a dyadic rational (every float value is one)."""
    if value.denominator & (value.denominator - 1):
        raise ValueError("not a dyadic rational")
    sign = "-" if value < 0 else ""
    magnitude = abs(value)
    places = magnitude.denominator.bit_length() - 1
    if places == 0:
        return sign + str(magnitude.numerator)
    digits = str(magnitude.numerator * 5**places).rjust(places + 1, "0")
    return f"{sign}{digits[:-places]}.{digits[-places:]}".rstrip("0").rstrip(".")


def _zeros_after_point(value: Fraction) -> int:
    fraction_digits = decimal_string(value).partition(".")[2]
    return len(fraction_digits) - len(fraction_digits.lstrip("0"))


def _log2_exact(value: Fraction) -> int:
    if value.numerator != 1 or value.denominator & (value.denominator - 1):
        raise ValueError("not a power of two")
    return -(value.denominator.bit_length() - 1)


def _pow2_form(value: Fraction) -> str:
    exponent = value.numerator.bit_length() - value.denominator.bit_length()
    significand = value / _pow2(exponent)
    if significand < 1:
        exponent -= 1
        significand *= 2
    return f"{decimal_string(significand)} \u00d7 2^{exponent}"


def _extremes(fmt: FloatFormat) -> tuple[int, int, Fraction, Fraction]:
    """(distinct finite values, values in [1, 2), largest, smallest positive)."""
    nan_patterns, inf_patterns, zero_patterns = _special_count(fmt)
    distinct = (1 << fmt.bits) - nan_patterns - inf_patterns - (zero_patterns - 1)
    largest = decode(fmt, _largest_pattern(fmt))
    smallest = decode(fmt, 1)
    if not isinstance(largest, Fraction) or not isinstance(smallest, Fraction):
        raise ValueError(f"{fmt.key}: the largest or smallest pattern is not finite")
    if fmt.bits <= ENUMERATION_LIMIT_BITS:
        values = finite_values(fmt.key)
        if len(values) != distinct or values[-1] != largest:
            raise ValueError(f"{fmt.key}: enumeration and counting disagree")
    return distinct, 1 << fmt.fraction_bits, largest, smallest


def float_facts(fmt: FloatFormat, computes: bool) -> dict[str, object]:
    nan_patterns, inf_patterns, zero_patterns = _special_count(fmt)
    distinct, in_one_two, largest, smallest = _extremes(fmt)
    predecessor = decode(fmt, _largest_pattern(fmt) - 1)
    if not isinstance(predecessor, Fraction):
        raise ValueError(f"{fmt.key}: the pattern below the largest is not finite")
    gap = largest - predecessor
    smallest_normal = _pow2(1 - fmt.bias)
    role = "computes" if computes else ("grid" if fmt.key in _GRIDS else "context")
    return {
        "key": fmt.key, "name": fmt.name, "kind": "float", "role": role, "bits": fmt.bits,
        "exponent_bits": fmt.exponent_bits, "fraction_bits": fmt.fraction_bits,
        "precision_bits": fmt.fraction_bits + 1, "bias": fmt.bias, "rule": fmt.rule,
        "patterns": 1 << fmt.bits, "nan_patterns": nan_patterns, "inf_patterns": inf_patterns,
        "zero_patterns": zero_patterns,
        "finite_patterns": (1 << fmt.bits) - nan_patterns - inf_patterns,
        "distinct_finite": distinct, "values_1_to_2": in_one_two,
        "subnormal_count": (1 << fmt.fraction_bits) - 1,
        "next_after_one": decimal_string(1 + _pow2(-fmt.fraction_bits)),
        "next_after_one_pow2": -fmt.fraction_bits,
        "step_at_one": decimal_string(_pow2(-fmt.fraction_bits)),
        "largest": decimal_string(largest), "largest_digits": len(str(int(largest))),
        "largest_exact": _pow2_form(largest),
        "smallest_normal": decimal_string(smallest_normal), "smallest_normal_pow2": 1 - fmt.bias,
        "smallest_normal_zeros": _zeros_after_point(smallest_normal),
        "smallest_subnormal": decimal_string(smallest),
        "smallest_subnormal_pow2": _log2_exact(smallest),
        "smallest_subnormal_zeros": _zeros_after_point(smallest),
        "has_infinity": fmt.rule == "ieee", "has_negative_zero": fmt.rule != "fnuz",
        "predecessor_of_largest": decimal_string(predecessor), "gap_at_top": decimal_string(gap),
        "gap_at_top_pow2": gap.numerator.bit_length() - 1 if gap.denominator == 1 else None,
        "gap_at_top_digits": len(str(int(gap))),
        "integer_limit": 1 << (fmt.fraction_bits + 1), "integer_limit_pow2": fmt.fraction_bits + 1,
    }  # fmt: skip


def int_facts(fmt: IntFormat) -> dict[str, object]:
    low, high = -(1 << (fmt.bits - 1)), (1 << (fmt.bits - 1)) - 1
    return {
        "key": fmt.key, "name": fmt.name, "kind": "int", "role": "context", "bits": fmt.bits,
        "patterns": 1 << fmt.bits, "distinct_finite": high - low + 1,
        "distinct_symmetric": 2 * high + 1, "smallest": str(low), "largest": str(high),
        "largest_digits": len(str(high)), "values_1_to_2": 1, "next_after_one": "2",
        "predecessor_of_largest": str(high - 1), "gap_at_top": "1", "gap_at_top_digits": 1,
        "integer_limit": None,
    }  # fmt: skip


def _round_integer(fmt: IntFormat, value: Fraction) -> tuple[Fraction | None, str]:
    low, high = -(1 << (fmt.bits - 1)), (1 << (fmt.bits - 1)) - 1
    nearest = round(value)  # Python rounds half to even
    if not low <= nearest <= high:
        return None, "overflow"
    if nearest == value:
        return Fraction(nearest), "exact"
    return Fraction(nearest), "zero" if nearest == 0 else "rounded"


def round_value(fmt: FloatFormat | IntFormat, value: Fraction) -> tuple[Fraction | None, str]:
    """Round to nearest, ties to even, exactly: (value, exact|rounded|subnormal|zero|overflow)."""
    if isinstance(fmt, IntFormat):
        return _round_integer(fmt, value)
    if value == 0:
        return Fraction(0), "exact"
    magnitude = abs(value)
    exponent = magnitude.numerator.bit_length() - magnitude.denominator.bit_length()
    if _pow2(exponent) > magnitude:
        exponent -= 1
    lowest = 1 - fmt.bias
    quantum = _pow2(max(exponent, lowest) - fmt.fraction_bits)
    steps = magnitude / quantum
    whole = steps.__floor__()
    remainder = steps - whole
    if remainder > _HALF or (remainder == _HALF and whole % 2):
        whole += 1
    rounded = whole * quantum
    if rounded > Fraction(decimal_string(_extremes(fmt)[2])):
        return None, "overflow"
    if rounded == 0:
        return Fraction(0), "zero"
    if rounded == magnitude:
        status = "exact"
    else:
        status = "subnormal" if rounded < _pow2(lowest) else "rounded"
    return (-rounded if value < 0 else rounded), status


def number_format_facts(computed: tuple[str, ...]) -> dict[str, object]:
    """All format facts; ``computed`` lists the data types the engines compute or store in."""
    unknown = set(computed) - {fmt.key for fmt in FLOATS}
    if unknown:
        raise ValueError(
            "PROTOCOL-001 names a data type the number pages do not know: " + str(unknown)
        )
    floats = {fmt.key: float_facts(fmt, fmt.key in computed) for fmt in FLOATS}
    for fmt in FLOATS:  # adding one stops changing a whole number at 2**(fraction bits + 1)
        limit = Fraction(1 << (fmt.fraction_bits + 1))
        if round_value(fmt, limit + 1) != (limit, "rounded"):
            raise ValueError(f"{fmt.key}: adding one past the integer limit does not round back")
    examples = [
        {
            "text": text,
            "values": {key: _example_cell(_BY_KEY[key], Fraction(text)) for key in MAIN},
        }
        for text in _EXAMPLES
    ]
    return {
        "formats": {**floats, **{fmt.key: int_facts(fmt) for fmt in INTS}},
        "main": list(MAIN),
        "computed": list(computed),
        "examples": examples,
        "enumeration_limit_bits": ENUMERATION_LIMIT_BITS,
    }


def _example_cell(fmt: FloatFormat | IntFormat, value: Fraction) -> dict[str, str | None]:
    rounded, status = round_value(fmt, value)
    return {"value": None if rounded is None else decimal_string(rounded), "status": status}
