"""Closed semantic element-data-type identifiers used by JAX views."""

from enum import StrEnum


class ElementDataType(StrEnum):
    """One NUMERICS-001 element-data-type identity."""

    FP32 = "fp32"
    FP64 = "fp64"
    FP16 = "fp16"
    BF16 = "bf16"
    UINT8 = "uint8"
    INT8 = "int8"
    UINT32 = "uint32"
    UINT64 = "uint64"

    @property
    def byte_count(self) -> int:
        """Return the exact storage width of one value."""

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
