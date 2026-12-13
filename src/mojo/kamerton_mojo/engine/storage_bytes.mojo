"""Exact little-endian byte and bit packing shared by CPU and MAX GPU backends."""

from std.collections import List
from std.math import isfinite
from std.memory import Pointer, bitcast


from kamerton_mojo.kernels.core.forward_kernels import load_storage_fp32


def pack_storage_bytes[
    dtype: DType
](src: Pointer[Scalar[dtype], MutAnyOrigin], count: Int) -> List[UInt8]:
    """Copy exact raw little-endian storage bytes without rounding or conversion."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    comptime width = 2 if dtype == DType.bfloat16 else 4
    var out = List[UInt8](capacity=count * width)
    for idx in range(count):
        var bits: UInt32
        comptime if dtype == DType.bfloat16:
            bits = UInt32(
                bitcast[DType.uint16](
                    rebind[BFloat16](src.unsafe_offset(idx)[])
                )
            )
        else:
            bits = bitcast[DType.uint32](
                rebind[Float32](src.unsafe_offset(idx)[])
            )
        for shift in range(width):
            out.append(UInt8(bits >> UInt32(shift * 8)))
    return out^


def validate_storage_payload[
    dtype: DType
](payload: List[UInt8], count: Int) raises:
    """Validate positive element count and exact byte length before allocation."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    comptime width = 2 if dtype == DType.bfloat16 else 4
    if count <= 0 or len(payload) != count * width:
        raise Error("storage_bytes:payload_extent_mismatch")


def unpack_storage_bytes[
    dtype: DType
](
    payload: List[UInt8],
    count: Int,
    dst: Pointer[Scalar[dtype], MutAnyOrigin],
) raises:
    """Decode exact raw little-endian storage bytes into typed contiguous storage."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    comptime width = 2 if dtype == DType.bfloat16 else 4
    validate_storage_payload[dtype](payload, count)
    for idx in range(count):
        var bits = UInt32(0)
        for shift in range(width):
            bits |= UInt32(payload[idx * width + shift]) << UInt32(shift * 8)
        comptime if dtype == DType.bfloat16:
            dst.unsafe_offset(idx)[] = rebind[Scalar[dtype]](
                bitcast[DType.bfloat16](UInt16(bits))
            )
        else:
            dst.unsafe_offset(idx)[] = rebind[Scalar[dtype]](
                bitcast[DType.float32](bits)
            )


def extract_storage_bits[
    dtype: DType
](src: Pointer[Scalar[dtype], MutAnyOrigin], count: Int) raises -> List[UInt64]:
    """Extract canonical unsigned storage words while rejecting any non-finite value."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    var bits = List[UInt64](capacity=count)
    for idx in range(count):
        var raw = src.unsafe_offset(idx)[]
        if not isfinite(load_storage_fp32[dtype](raw)):
            raise Error("storage_bytes:non_finite")
        comptime if dtype == DType.bfloat16:
            bits.append(UInt64(bitcast[DType.uint16](rebind[BFloat16](raw))))
        else:
            bits.append(UInt64(bitcast[DType.uint32](rebind[Float32](raw))))
    return bits^
