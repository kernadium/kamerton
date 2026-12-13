"""Engine-owned dtype admission over the shared direct storage-bit mechanism."""

from kamerton_python_shared.data_type.scalar_conversion import (
    binary64_to_bfloat16_bits,
    binary64_to_binary32_bits,
)

from .element_data_type import ElementDataType


def convert_scalar(source_bits: int, destination_dtype: ElementDataType) -> int:
    """Convert exact binary64 bits directly to one admitted destination representation."""
    if destination_dtype is ElementDataType.FP32:
        return binary64_to_binary32_bits(source_bits)
    if destination_dtype is ElementDataType.BF16:
        return binary64_to_bfloat16_bits(source_bits)
    raise ValueError("scalar conversion destination must be fp32 or bf16")
