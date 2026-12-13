"""Closed semantic element-data-type registry."""

from __future__ import annotations

from enum import Enum


class ElementDataType(Enum):
    """One admitted numerical element data type."""

    FP32 = "fp32"
    FP64 = "fp64"
    FP16 = "fp16"
    BF16 = "bf16"
    UINT8 = "uint8"
    INT8 = "int8"
    UINT32 = "uint32"
    UINT64 = "uint64"

    @classmethod
    def from_identifier(cls, value: str) -> ElementDataType:
        try:
            return cls(value)
        except (TypeError, ValueError) as error:
            raise ValueError("unknown element data type") from error

    @property
    def identifier(self) -> str:
        return self.value

    @property
    def byte_count(self) -> int:
        return _DATA_TYPE_BYTE_COUNTS[self]


_DATA_TYPE_BYTE_COUNTS = {
    ElementDataType.FP32: 4,
    ElementDataType.FP64: 8,
    ElementDataType.FP16: 2,
    ElementDataType.BF16: 2,
    ElementDataType.UINT8: 1,
    ElementDataType.INT8: 1,
    ElementDataType.UINT32: 4,
    ElementDataType.UINT64: 8,
}
