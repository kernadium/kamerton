"""Admitted scalar operations for exact PRNG-001 normal conversion."""

from std.collections import List
from std.math import fma, isfinite, sqrt
from std.memory import bitcast

from kamerton_mojo.random_number_generation.core_math_logarithm import (
    _CoreMathLogarithm,
    _PORT_REVISION,
    _UPSTREAM_REVISION,
    _UPSTREAM_SOURCE_SHA256,
)
from kamerton_mojo.random_number_generation.errors import RandomInputError


comptime _BATTERY_REVISION = "strict_scalar_semantics_battery_v1"
comptime _PROVIDER_IDENTITY = (
    "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_"
    "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_"
    "mojo_core_math_logf_port_v1_strict_scalar_semantics_battery_v1"
)


@no_inline
def _add_then_subtract64(large: Float64, increment: Float64) -> Float64:
    var rounded = large + increment
    return rounded - large


@no_inline
def _add_then_subtract32(large: Float32, increment: Float32) -> Float32:
    var rounded = large + increment
    return rounded - large


@no_inline
def _multiply64(left: Float64, right: Float64) -> Float64:
    return left * right


@no_inline
def _add64(left: Float64, right: Float64) -> Float64:
    return left + right


@no_inline
def _square_then_add32(first: Float32, second: Float32) -> Float32:
    return _strict_add32(
        _strict_multiply32(first, first), _strict_multiply32(second, second)
    )


@no_inline
def _strict_add32(left: Float32, right: Float32) -> Float32:
    return left + right


@no_inline
def _strict_subtract32(left: Float32, right: Float32) -> Float32:
    return left - right


@no_inline
def _strict_multiply32(left: Float32, right: Float32) -> Float32:
    return left * right


@no_inline
def _strict_divide32(numerator: Float32, denominator: Float32) -> Float32:
    return numerator / denominator


@no_inline
def _strict_square_root32(value: Float32) -> Float32:
    return sqrt(value)


def _environment_witnesses_supported() -> Bool:
    var large = bitcast[DType.float64](UInt64(0x4340000000000000))
    var multiply_left = bitcast[DType.float64](UInt64(0x3FF0000002000000))
    var multiply_right = bitcast[DType.float64](UInt64(0x3FEFFFFFFC000000))
    var half_ulp = bitcast[DType.float32](UInt32(0x33800000))
    var square_first = bitcast[DType.float32](UInt32(0x3E727F24))
    var square_second = bitcast[DType.float32](UInt32(0x3CCBB16D))
    return (
        bitcast[DType.uint64](_add_then_subtract64(large, 1)) == 0
        and bitcast[DType.uint32](_add_then_subtract32(1, half_ulp)) == 0
        and bitcast[DType.uint64](
            _add64(_multiply64(multiply_left, multiply_right), -1)
        )
        == 0
        and bitcast[DType.uint64](
            fma(multiply_left, multiply_right, Float64(-1))
        )
        == UInt64(0xBC90000000000000)
        and bitcast[DType.uint32](
            _square_then_add32(square_first, square_second)
        )
        == UInt32(0x3D683CEA)
        and bitcast[DType.uint32](
            fma(
                square_first,
                square_first,
                _strict_multiply32(square_second, square_second),
            )
        )
        == UInt32(0x3D683CEB)
        and bitcast[DType.uint32](_strict_add32(1, half_ulp))
        == UInt32(0x3F800000)
        and bitcast[DType.uint32](
            _strict_add32(bitcast[DType.float32](UInt32(0x3F800001)), half_ulp)
        )
        == UInt32(0x3F800002)
    )


def _logarithm_witnesses_supported(
    logarithm: _CoreMathLogarithm,
) -> Bool:
    var inputs: List[UInt32] = [
        0x00000001,
        0x007FFFFF,
        0x00800000,
        0x00800001,
        0x3F000000,
        0x3F3504F3,
        0x3F7FFFFF,
        0x3F800000,
        0x3F800001,
        0x40000000,
        0x41200001,
        0x7F7FFFFF,
    ]
    var expected: List[UInt32] = [
        0xC2CE8ED0,
        0xC2AEAC50,
        0xC2AEAC50,
        0xC2AEAC50,
        0xBF317218,
        0xBEB17219,
        0xB3800000,
        0x00000000,
        0x33FFFFFF,
        0x3F317218,
        0x40135D8E,
        0x42B17218,
    ]
    for index in range(len(inputs)):
        var observed: Float32
        try:
            observed = logarithm.logarithm(
                bitcast[DType.float32](inputs[index])
            )
        except _:
            return False
        if bitcast[DType.uint32](observed) != expected[index]:
            return False
    return True


def _division_and_square_root_witnesses_supported() -> Bool:
    return (
        bitcast[DType.uint32](_strict_divide32(1, 3)) == UInt32(0x3EAAAAAB)
        and bitcast[DType.uint32](
            _strict_divide32(bitcast[DType.float32](UInt32(1)), 2)
        )
        == 0
        and bitcast[DType.uint32](
            _strict_divide32(bitcast[DType.float32](UInt32(3)), 2)
        )
        == 2
        and bitcast[DType.uint32](
            _strict_square_root32(bitcast[DType.float32](UInt32(1)))
        )
        == UInt32(0x1A3504F3)
        and bitcast[DType.uint32](
            _strict_square_root32(bitcast[DType.float32](UInt32(0x3F7FFFFF)))
        )
        == UInt32(0x3F7FFFFF)
    )


struct _StrictNormalMath(Movable):
    """One provider admitted only after the frozen 25 witnesses pass."""

    var _logarithm: _CoreMathLogarithm

    def __init__(out self) raises RandomInputError:
        var logarithm = _CoreMathLogarithm()
        if not (
            _environment_witnesses_supported()
            and _division_and_square_root_witnesses_supported()
            and _logarithm_witnesses_supported(logarithm)
        ):
            raise RandomInputError.strict_scalar_semantics_unsupported
        self._logarithm = logarithm^

    def identity(self) -> String:
        _ = (
            _UPSTREAM_REVISION,
            _UPSTREAM_SOURCE_SHA256,
            _PORT_REVISION,
            _BATTERY_REVISION,
        )
        return _PROVIDER_IDENTITY

    def sum32(self, left: Float32, right: Float32) -> Float32:
        return _strict_add32(left, right)

    def subtract32(self, left: Float32, right: Float32) -> Float32:
        return _strict_subtract32(left, right)

    def multiply32(self, left: Float32, right: Float32) -> Float32:
        return _strict_multiply32(left, right)

    def log32(self, value: Float32) raises RandomInputError -> Float32:
        return self._logarithm.logarithm(value)

    def divide32(
        self, numerator: Float32, denominator: Float32
    ) raises RandomInputError -> Float32:
        if (
            not isfinite(numerator)
            or not isfinite(denominator)
            or (bitcast[DType.uint32](denominator) & UInt32(0x7FFFFFFF)) == 0
        ):
            raise RandomInputError.strict_normal_math_input_invalid
        return _strict_divide32(numerator, denominator)

    def square_root32(self, value: Float32) raises RandomInputError -> Float32:
        var bits = bitcast[DType.uint32](value)
        if not isfinite(value) or (
            (bits & UInt32(0x80000000)) != 0
            and (bits & UInt32(0x7FFFFFFF)) != 0
        ):
            raise RandomInputError.strict_normal_math_input_invalid
        return _strict_square_root32(value)
