"""Pinned correctly-rounded binary64 witness for graph elementary traces."""

import struct
from typing import Final, cast

import numpy as np

from ...data_type import Float64Tensor, immutable_float64_tensor
from ...data_type.binary32 import (
    BINARY64_FORMAT,
    MpfValue,
    MpmathContext,
    context,
    mpf_to_binary32_bits,
    mpf_to_ieee_bits,
)
from ...diagnostics.tolerance_asset_records import STRICT_GRAPH_MATH_IDENTITY
from ...errors import CanonicalReferenceError
from ...kernels.numeric_trace import ElementaryFunctionTrace

_PRECISIONS: Final = (256, 512)
_FRACTION_BITS: Final = 52
_FRACTION_MASK: Final = (1 << _FRACTION_BITS) - 1
_IMPLICIT_BIT: Final = 1 << _FRACTION_BITS
_EXPONENT_MASK: Final = 0x7FF
_EXPONENT_BIAS: Final = 1023
_SUBNORMAL_SCALE_POWER: Final = 1074


def _float_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<d", struct.pack("<Q", bits))[0])


def _float32_from_bits(bits: int) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<I", bits))[0])


def _bits_from_float(value: float) -> int:
    return cast(int, struct.unpack("<Q", struct.pack("<d", value))[0])


def _mpf_from_float(context: MpmathContext, value: float) -> MpfValue:
    raw_bits = _bits_from_float(value)
    exponent_field = (raw_bits >> _FRACTION_BITS) & _EXPONENT_MASK
    if exponent_field == _EXPONENT_MASK:
        raise CanonicalReferenceError("strict graph witness inputs must be finite")
    fraction = raw_bits & _FRACTION_MASK
    if exponent_field == 0:
        significand = fraction
        exponent = -_SUBNORMAL_SCALE_POWER
    else:
        significand = _IMPLICIT_BIT | fraction
        exponent = exponent_field - _EXPONENT_BIAS - _FRACTION_BITS
    sign = raw_bits >> 63
    return context.mpf((sign, significand, exponent, significand.bit_length()))


def _evaluate(trace: ElementaryFunctionTrace, precision: int) -> tuple[np.ndarray, np.ndarray]:
    current_context = context(precision)
    arguments = np.broadcast_arrays(*trace.arguments)
    binary64 = np.empty(trace.result.size, dtype=np.uint64)
    binary32 = np.empty(trace.result.size, dtype=np.uint32)
    flattened = tuple(argument.reshape(-1) for argument in arguments)
    for index in range(trace.result.size):
        values = tuple(
            _mpf_from_float(current_context, float(argument[index])) for argument in flattened
        )
        match trace.function_family:
            case "division":
                evaluated = current_context.fdiv(values[0], values[1])
            case "exp":
                evaluated = current_context.exp(values[0])
            case "log":
                evaluated = current_context.log(values[0])
            case "reciprocal":
                evaluated = current_context.fdiv(current_context.mpf(1), values[0])
            case "sqrt":
                evaluated = current_context.sqrt(values[0])
        binary64[index] = mpf_to_ieee_bits(evaluated, BINARY64_FORMAT)
        binary32[index] = mpf_to_binary32_bits(evaluated)
    return (
        binary64.reshape(trace.result.shape),
        binary32.reshape(trace.result.shape),
    )


def correctly_rounded_graph_trace(
    trace: ElementaryFunctionTrace,
) -> tuple[Float64Tensor, Float64Tensor]:
    """Evaluate once per precision and return direct binary64 and binary32 RNE values."""

    if type(trace) is not ElementaryFunctionTrace or trace.result.size == 0:
        raise CanonicalReferenceError("strict graph witness requires a nonempty exact trace")
    low64, low32 = _evaluate(trace, _PRECISIONS[0])
    high64, high32 = _evaluate(trace, _PRECISIONS[1])
    if not np.array_equal(low64, high64) or not np.array_equal(low32, high32):
        raise CanonicalReferenceError("graph witness precisions disagree at a rounding boundary")
    values64 = np.fromiter(
        (_float_from_bits(int(bits)) for bits in low64.reshape(-1)),
        dtype=np.float64,
        count=low64.size,
    ).reshape(low64.shape)
    values32 = np.fromiter(
        (_float32_from_bits(int(bits)) for bits in low32.reshape(-1)),
        dtype=np.float64,
        count=low32.size,
    ).reshape(low32.shape)
    if not bool(np.isfinite(values64).all()) or not bool(np.isfinite(values32).all()):
        raise CanonicalReferenceError("strict graph witness result must remain finite")
    return immutable_float64_tensor(values64), immutable_float64_tensor(values32)


def correctly_rounded_binary64_trace(trace: ElementaryFunctionTrace) -> Float64Tensor:
    """Evaluate one finite trace twice and return exact binary64 RNE results."""

    return correctly_rounded_graph_trace(trace)[0]


__all__ = [
    "STRICT_GRAPH_MATH_IDENTITY",
    "correctly_rounded_binary64_trace",
    "correctly_rounded_graph_trace",
]
