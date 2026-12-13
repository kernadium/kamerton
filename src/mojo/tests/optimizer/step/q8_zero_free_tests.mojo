"""Unsigned moment storage and host-executed device-program scalar controls."""

from std.memory import bitcast
from std.testing import assert_equal, TestSuite
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.q8.q8_codec import (
    _decode_q8,
    _nearest_q8,
    _q8_table,
)
from kamerton_mojo.optimizer.q8.q8_codebooks import (
    _q8_codebook_upload_request,
)
from kamerton_mojo.optimizer.device_program.max_gpu_q8_optimizer import (
    _decode_q8_value,
)
from kamerton_mojo.optimizer.q8.q8_element import (
    _Q8PackedCodebook,
    _encode_q8_value,
    _nearest_q8_code,
    _q8_magnitude_bits,
)
from tests.optimizer.state.optimizer_state_create_support import _codec_encoded


def _decode(codes: List[UInt8], scales: List[UInt32]) raises -> List[UInt32]:
    try:
        return _decode_q8(codes, scales, OptimizerMomentKind.second)
    except error:
        raise Error("unsigned_decode:" + error.identifier())


def _device_scalar_decode(
    mut codes: List[UInt8],
    mut scales: List[UInt32],
    mut payload: List[UInt8],
    index: Int,
) -> UInt32:
    return bitcast[DType.uint32](
        _decode_q8_value(
            codes.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            scales.unsafe_ptr()
            .unsafe_bitcast[Float32]()
            .unsafe_origin_cast[MutAnyOrigin](),
            payload.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
            index,
        )
    )


def test_should_decode_positive_unsigned_minimum_when_scale_is_one() raises:
    # Given: A canonical endpoint-bearing positive-scale block and shared upload.
    var codes: List[UInt8] = [0, 255]
    var scales: List[UInt32] = [0x3F800000]
    var upload = _q8_codebook_upload_request()
    # When: Host storage and the device program's scalar decode consume it.
    var decoded = _decode(codes, scales)
    # Then: Code zero denotes a positive table value, not arithmetic zero.
    assert_equal(decoded, [UInt32(0x336C3924), UInt32(0x3F800000)])
    assert_equal(
        _device_scalar_decode(codes, scales, upload.unsigned, 0),
        UInt32(0x336C3924),
    )
    assert_equal(upload.unsigned[0], UInt8(0x24))
    assert_equal(upload.unsigned[1], UInt8(0x39))
    assert_equal(upload.unsigned[2], UInt8(0x6C))
    assert_equal(upload.unsigned[3], UInt8(0x33))


def test_should_preserve_zero_and_underflow_when_unsigned_scale_is_tiny_or_zero() raises:
    # Given: Canonical zero, smallest-normal and smallest-subnormal blocks.
    var upload = _q8_codebook_upload_request()
    for case_id in [String("zero"), "smallest_normal", "smallest_subnormal"]:
        var scale = UInt32(0)
        var codes: List[UInt8] = [0, 0, 0]
        var expected: List[UInt32] = [0, 0, 0]
        if case_id != "zero":
            scale = UInt32(
                0x00800000
            ) if case_id == "smallest_normal" else UInt32(1)
            codes = [UInt8(0), UInt8(1), UInt8(255)]
            expected = [
                UInt32(0),
                UInt32(3) if case_id == "smallest_normal" else UInt32(0),
                scale,
            ]
        var scales: List[UInt32] = [scale]
        # When: Both scalar implementations perform the prescribed one R32 multiply.
        var observed = _decode(codes, scales)
        # Then: A positive table does not promise positive decoded subnormals.
        assert_equal(observed, expected, case_id)
        for index in range(3):
            assert_equal(
                _device_scalar_decode(codes, scales, upload.unsigned, index),
                expected[index],
                case_id,
            )


def test_should_choose_unsigned_nearest_code_when_crossing_the_first_boundary() raises:
    # Given: The adjacent FP32 values bracketing the nonrepresentable 0/1 midpoint.
    var words: List[UInt32] = [
        0,
        0x336C3924,
        0x344C02CE,
        0x344C02CF,
        0x34AE7BAA,
    ]
    var expected: List[UInt8] = [0, 0, 0, 1, 1]
    var table = _q8_table(OptimizerMomentKind.second)
    var upload = _q8_codebook_upload_request()
    for index in range(len(words)):
        var normalized = bitcast[DType.float32](words[index])
        # When: Host and device scalar nearest search consume the same input.
        var host_code = _nearest_q8(normalized, table)
        var device_code = _nearest_q8_code(
            normalized,
            _Q8PackedCodebook(
                upload.unsigned.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
            ),
        )
        # Then: Selection follows distance, with no forced nonzero-code floor.
        assert_equal(host_code, expected[index], String(index))
        assert_equal(device_code, expected[index], String(index))
    _ = upload^


def test_should_encode_zero_from_values_and_scale_when_block_has_or_lacks_an_endpoint() raises:
    # Given: An all-zero block and a mixed block with an exact-zero coordinate.
    var upload = _q8_codebook_upload_request()
    for case_id in [String("all_zero"), "positive_scale"]:
        var endpoint = UInt32(0) if case_id == "all_zero" else UInt32(
            0x3F800000
        )
        var words: List[UInt32] = [0, endpoint]
        var values: List[Float32] = [0, bitcast[DType.float32](endpoint)]
        var encoded = _codec_encoded(words, OptimizerMomentKind.second)
        var host_codes: List[UInt8]
        var host_scales: List[UInt32]
        try:
            host_codes = encoded.q8_codes()
            host_scales = encoded.q8_scale_bits()
        except error:
            raise Error("unsigned_encode:" + error.identifier())
        var codebook = _Q8PackedCodebook(
            upload.unsigned.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        )
        # When: The device program's per-element scale and code maths run on the host;
        # the block maximum (a shared-memory reduction on the GPU) is taken here.
        var scale_bits = UInt32(0)
        for value in values:
            var magnitude = _q8_magnitude_bits(value, 1)
            assert_equal(magnitude != UInt32(0xFFFFFFFF), True, case_id)
            scale_bits = max(scale_bits, magnitude)
        var codes = List[UInt8]()
        for value in values:
            codes.append(_encode_q8_value(value, scale_bits, 1, codebook))
        # Then: Zero scale alone gives an all-zero decode; positive scale retains code0.
        assert_equal(codes, host_codes, case_id)
        assert_equal(scale_bits, endpoint, case_id)
        assert_equal(host_scales[0], endpoint, case_id)
        assert_equal(codes[0], UInt8(0), case_id)
        var decoded = _decode(host_codes, host_scales)
        assert_equal(
            decoded[0],
            UInt32(0) if case_id == "all_zero" else UInt32(0x336C3924),
            case_id,
        )
    _ = upload^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
