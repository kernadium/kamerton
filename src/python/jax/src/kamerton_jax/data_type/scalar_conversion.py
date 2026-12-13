"""Shared Python-family direct scalar conversion boundary."""

from __future__ import annotations

import math
import struct

from kamerton_python_shared.data_type.scalar_conversion import (
    binary64_to_bfloat16_bits,
    binary64_to_binary32_bits,
)

from .element_data_type import ElementDataType
from .errors import DataTypeError, DataTypeErrorCode

_FP32_EXPONENT_MASK = 0x7F80_0000  # contract: IEEE binary32 all-ones exponent.
_BF16_EXPONENT_MASK = 0x7F80  # contract: IEEE bfloat16 all-ones exponent.
_ROUTE_IDENTIFIERS = {
    ElementDataType.FP32: "fp64_to_fp32_direct_rne_v1",
    ElementDataType.BF16: "fp64_to_bf16_direct_rne_v1",
}


def _require_destination(destination_dtype: object) -> ElementDataType:
    if type(destination_dtype) is not ElementDataType or destination_dtype not in (
        ElementDataType.FP32,
        ElementDataType.BF16,
    ):
        raise DataTypeError(
            DataTypeErrorCode.UNSUPPORTED_DESTINATION_DTYPE,
            "scalar conversion destination must be fp32 or bf16",
        )
    return destination_dtype


def _route_identifier(destination_dtype: ElementDataType) -> str:
    return _ROUTE_IDENTIFIERS[destination_dtype]


def convert_scalar(source: float, destination_dtype: ElementDataType) -> int:
    """Round one finite binary64 scalar once and return exact destination storage bits."""

    destination_dtype = _require_destination(destination_dtype)
    if type(source) is not float:
        raise DataTypeError(
            DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE,
            "scalar conversion source must be an exact binary64 float",
            ElementDataType.FP64,
        )
    if not math.isfinite(source):
        raise DataTypeError(
            DataTypeErrorCode.NONFINITE,
            "scalar conversion source must be finite",
            ElementDataType.FP64,
        )
    source_bits = struct.unpack("<Q", struct.pack("<d", source))[0]
    if destination_dtype is ElementDataType.BF16:
        destination_bits = binary64_to_bfloat16_bits(source_bits)
        exponent_mask = _BF16_EXPONENT_MASK
    else:
        destination_bits = binary64_to_binary32_bits(source_bits)
        exponent_mask = _FP32_EXPONENT_MASK
    if destination_bits & exponent_mask == exponent_mask:
        raise DataTypeError(
            DataTypeErrorCode.NONFINITE,
            "scalar conversion destination must be finite",
            destination_dtype,
        )
    return destination_bits


__all__ = ["convert_scalar"]
