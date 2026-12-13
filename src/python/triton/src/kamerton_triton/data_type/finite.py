"""Authenticated NUMERICS-001 finite validation without payload canonicalization."""

from __future__ import annotations

import math

from .binding import _authenticate_finite_validation_binding
from .element_data_type import ElementDataType
from .errors import (
    DataTypeBindingAuthenticationError,
    DataTypeError,
    NonFiniteError,
)
from .tensor_view import TensorView

_BINARY64_EXPONENT_MASK = 0x7FF0_0000_0000_0000  # contract: IEEE binary64 exponent.
_BINARY64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF  # derived: complete 64-bit storage domain.
_BINARY32_EXPONENT_MASK = 0x7F80_0000  # contract: IEEE binary32 all-ones exponent.
_BINARY32_MAXIMUM = 0xFFFF_FFFF  # derived: complete 32-bit storage domain.
_BINARY16_MAXIMUM = 0xFFFF  # derived: complete 16-bit storage domain.
_BFLOAT16_EXPONENT_MASK = 0x7F80  # contract: IEEE bfloat16 all-ones exponent.
_INTEGER_RANGES = {
    ElementDataType.UINT8: (0, 0xFF),
    ElementDataType.INT8: (-0x80, 0x7F),
    ElementDataType.UINT32: (0, 0xFFFF_FFFF),
    ElementDataType.UINT64: (0, 0xFFFF_FFFF_FFFF_FFFF),
}


def _require_stored_bits(bits: int, maximum: int, element_data_type: ElementDataType) -> None:
    if type(bits) is not int or not 0 <= bits <= maximum:
        raise DataTypeError(
            f"{element_data_type.identifier} bits are outside their unsigned storage range",
            element_data_type,
        )


def _validate_stored_bits(
    bits: int,
    maximum: int,
    exponent_mask: int,
    element_data_type: ElementDataType,
) -> None:
    _require_stored_bits(bits, maximum, element_data_type)
    if bits & exponent_mask == exponent_mask:
        raise NonFiniteError(
            f"{element_data_type.identifier} value must be finite",
            element_data_type,
        )


def _validate_binary64_value(value: float) -> None:
    if type(value) is not float:
        raise DataTypeError(
            "finite scalar validation requires an exact host binary64 value",
            ElementDataType.FP64,
        )
    if not math.isfinite(value):
        raise NonFiniteError(
            "fp64 value must be finite",
            ElementDataType.FP64,
        )


def _validate_payload_bits(bits: int, element_data_type: ElementDataType) -> None:
    if element_data_type is ElementDataType.FP64:
        _validate_stored_bits(
            bits,
            _BINARY64_MAXIMUM,
            _BINARY64_EXPONENT_MASK,
            element_data_type,
        )
        return
    if element_data_type is ElementDataType.FP32:
        _validate_stored_bits(
            bits,
            _BINARY32_MAXIMUM,
            _BINARY32_EXPONENT_MASK,
            element_data_type,
        )
        return
    if element_data_type is ElementDataType.BF16:
        _validate_stored_bits(
            bits,
            _BINARY16_MAXIMUM,
            _BFLOAT16_EXPONENT_MASK,
            element_data_type,
        )
        return
    if element_data_type is ElementDataType.FP16:
        raise DataTypeBindingAuthenticationError(
            "fp16 finite validation is not admitted: NUMERICS-001 excludes fp16 loss scaling"
        )
    minimum, maximum = _INTEGER_RANGES[element_data_type]
    if type(bits) is not int or not minimum <= bits <= maximum:
        raise DataTypeError(
            f"{element_data_type.identifier} value is outside its exact storage range",
            element_data_type,
        )


def _validate_tensor(
    view: TensorView,
    binding_dtype: ElementDataType,
    payload_reader: object,
) -> None:
    if view.descriptor.element_dtype is not binding_dtype:
        raise DataTypeBindingAuthenticationError(
            "finite-validation TensorView dtype does not match authenticated authority"
        )
    if not callable(payload_reader):
        raise DataTypeBindingAuthenticationError(
            "authenticated finite-validation tensor reader is unavailable"
        )
    for payload_bits in payload_reader(view):
        _validate_payload_bits(payload_bits, binding_dtype)


def validate_finite(value: object, binding: object) -> None:
    """Validate one closed scalar or TensorView under authenticated finite authority."""

    authority = _authenticate_finite_validation_binding(binding)
    if type(value) is float:
        if authority.dtype is not ElementDataType.FP64:
            raise DataTypeBindingAuthenticationError(
                "finite scalar dtype does not match authenticated authority"
            )
        _validate_binary64_value(value)
        return
    if type(value) is TensorView:
        _validate_tensor(value, authority.dtype, authority.tensor_payload_reader)
        return
    raise DataTypeError(
        "finite validation requires an exact host binary64 scalar or admitted TensorView",
        authority.dtype,
    )
