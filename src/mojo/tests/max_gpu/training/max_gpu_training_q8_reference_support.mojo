"""Independent scalar q8 codec and unchanged protected edge-vector observations."""

from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
)
from std.math import (
    abs,
)
from std.memory import (
    bitcast,
)
from std.testing import (
    assert_equal,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint8_values,
    _filled_fp32_bits,
)


# The same value as the optimizer state's _Q8_BLOCK_SIZE.
# hardware: not_hardware contract: OPT-STATE-001 q8 block of 256 values.
comptime _Q8_BLOCK_SIZE = 256


comptime _FP32_MAGNITUDE_MASK = UInt32(0x7FFFFFFF)


struct _ExpectedQ8(Movable):
    var codes: List[UInt8]
    var scale_bits: List[UInt32]

    def __init__(
        out self, var codes: List[UInt8], var scale_bits: List[UInt32]
    ):
        self.codes = codes^
        self.scale_bits = scale_bits^


@no_inline
def _cpu_codec_divide(left: Float32, right: Float32) -> Float32:
    return left / right


@no_inline
def _cpu_codec_multiply(left: Float32, right: Float32) -> Float32:
    return left * right


def _codebook_values(
    context: DeviceContext, mut payload: DeviceBuffer[DType.uint8]
) raises -> List[Float32]:
    var bytes = _device_uint8_values(context, payload)
    assert_equal(len(bytes), 1024)
    var values = List[Float32](capacity=256)
    for code in range(256):
        var offset = 4 * code
        var bits = (
            UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << UInt32(8))
            | (UInt32(bytes[offset + 2]) << UInt32(16))
            | (UInt32(bytes[offset + 3]) << UInt32(24))
        )
        values.append(bitcast[DType.float32](bits))
    return values^


def _nearest_cpu_q8_code(normalized: Float32, codebook: List[Float32]) -> UInt8:
    var target = Float64(normalized)
    var nearest = UInt8(0)
    var nearest_distance = abs(Float64(codebook[0]) - target)
    for code in range(1, 256):
        var distance = abs(Float64(codebook[code]) - target)
        if distance < nearest_distance:
            nearest = UInt8(code)
            nearest_distance = distance
    return nearest


def _cpu_encode_q8(
    logical_bits: List[UInt32],
    codebook: List[Float32],
    second_moment: Bool,
) -> _ExpectedQ8:
    var codes = List[UInt8](capacity=len(logical_bits))
    for _ in range(len(logical_bits)):
        codes.append(UInt8(0))
    var scale_bits = List[UInt32](
        capacity=(len(logical_bits) + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
    )
    for start in range(0, len(logical_bits), _Q8_BLOCK_SIZE):
        var stop = min(start + _Q8_BLOCK_SIZE, len(logical_bits))
        var maximum = UInt32(0)
        for logical_index in range(start, stop):
            var magnitude = logical_bits[logical_index] & _FP32_MAGNITUDE_MASK
            if magnitude > maximum:
                maximum = magnitude
        scale_bits.append(maximum)
        if maximum == 0:
            var zero_code = UInt8(0) if second_moment else UInt8(127)
            for logical_index in range(start, stop):
                codes[logical_index] = zero_code
            continue
        var scale = bitcast[DType.float32](maximum)
        for logical_index in range(start, stop):
            var bits = logical_bits[logical_index]
            if not second_moment and (bits & _FP32_MAGNITUDE_MASK) == 0:
                codes[logical_index] = UInt8(127)
            else:
                var value = bitcast[DType.float32](bits)
                codes[logical_index] = _nearest_cpu_q8_code(
                    _cpu_codec_divide(value, scale), codebook
                )
    return _ExpectedQ8(codes^, scale_bits^)


def _cpu_decode_q8(
    codes: List[UInt8],
    scale_bits: List[UInt32],
    codebook: List[Float32],
) -> List[UInt32]:
    var logical = List[UInt32](capacity=len(codes))
    for logical_index in range(len(codes)):
        var scale = bitcast[DType.float32](
            scale_bits[logical_index // _Q8_BLOCK_SIZE]
        )
        logical.append(
            bitcast[DType.uint32](
                _cpu_codec_multiply(scale, codebook[Int(codes[logical_index])])
            )
        )
    return logical^


def _signed_q8_edge_bits() -> List[UInt32]:
    var first_bits = _filled_fp32_bits(769)
    var scale_one_bits: List[UInt32] = [
        0xBF800000,
        0xBF000000,
        0xBDCCCCCD,
        0xBC23D70A,
        0xB8D1B717,
        0x80000000,
        0x00000000,
        0x38D1B717,
        0x3C23D70A,
        0x3DCCCCCD,
        0x3F000000,
        0x3F800000,
        0x3F020000,
    ]
    for index in range(len(scale_one_bits)):
        first_bits[index] = scale_one_bits[index]
    first_bits[256] = 0x00000001
    first_bits[257] = 0x80000001
    first_bits[258] = 0x006CE3EE
    first_bits[512] = 0x00000009
    first_bits[513] = 0x80000009
    first_bits[514] = 0x0000004F
    first_bits[768] = 0x80000000
    return first_bits^


def _unsigned_q8_edge_bits() -> List[UInt32]:
    var second_bits = _filled_fp32_bits(257)
    var unsigned_scale_one_bits: List[UInt32] = [
        0x00000000,
        0x322BCC77,
        0x358637BD,
        0x38D1B717,
        0x3C23D70A,
        0x3DCCCCCD,
        0x3F000000,
        0x3F800000,
        0x3DF80000,
    ]
    for index in range(len(unsigned_scale_one_bits)):
        second_bits[index] = unsigned_scale_one_bits[index]
    return second_bits^


def _assert_signed_q8_edge_encoding(
    context: DeviceContext,
    mut first_codes: DeviceBuffer[DType.uint8],
    mut first_scales: DeviceBuffer[DType.float32],
) raises:
    var observed_first = _device_uint8_values(context, first_codes)
    var expected_scale_one_codes: List[UInt8] = [
        0,
        35,
        64,
        96,
        120,
        127,
        127,
        134,
        158,
        190,
        219,
        255,
        220,
    ]
    for index in range(len(expected_scale_one_codes)):
        assert_equal(observed_first[index], expected_scale_one_codes[index])
    assert_equal(observed_first[256], UInt8(127))
    assert_equal(observed_first[257], UInt8(127))
    assert_equal(observed_first[258], UInt8(255))
    assert_equal(observed_first[512], UInt8(191))
    assert_equal(observed_first[513], UInt8(63))
    assert_equal(observed_first[514], UInt8(255))
    assert_equal(observed_first[768], UInt8(127))
    assert_equal(
        _device_fp32_bits(context, first_scales),
        [
            UInt32(0x3F800000),
            UInt32(0x006CE3EE),
            UInt32(0x0000004F),
            UInt32(0),
        ],
    )


def _assert_unsigned_q8_edge_encoding(
    context: DeviceContext,
    mut second_codes: DeviceBuffer[DType.uint8],
    mut second_scales: DeviceBuffer[DType.float32],
) raises:
    var observed_second = _device_uint8_values(context, second_codes)
    var expected_unsigned_codes: List[UInt8] = [
        0,
        0,
        2,
        14,
        62,
        126,
        183,
        255,
        129,
    ]
    for index in range(len(expected_unsigned_codes)):
        assert_equal(observed_second[index], expected_unsigned_codes[index])
    assert_equal(observed_second[256], UInt8(0))
    assert_equal(
        _device_fp32_bits(context, second_scales),
        [UInt32(0x3F800000), UInt32(0)],
    )
