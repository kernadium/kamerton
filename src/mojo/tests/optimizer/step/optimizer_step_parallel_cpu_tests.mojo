"""Deterministic multi-block parity and error-precedence tests for CPU optimizer parallelism."""

from std.collections import List
from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import (
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.cryptography.sha256 import _Sha256Stream, _sha256_hex
from kamerton_mojo.cryptography.sha256_shani import _cpuid_has_sha_ni
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.cohort_mapping import (
    _DeviceCohortMapping,
    _device_cohort_mapping,
)
from kamerton_mojo.optimizer.q8.q8_codec import _decode_q8, _validate_q8
from kamerton_mojo.optimizer.q8.q8_element import _Q8_BLOCK_SIZE, _q8_zero_code
from kamerton_mojo.runner.optimizer.cpu_digest_ops import cpu_crc32_f32_parallel
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    cpu_validate_q8_moment,
)
from kamerton_mojo.tensorpack.crc32 import (
    _CRC32_CHUNK_BYTES,
    _crc32_byte,
    _crc32_host_raw_slice8,
    _crc32_shift_chunk,
    _crc32_shift_zeros,
)
from kamerton_mojo.tensorpack.wire import _payload_crc32
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
)
from tests.optimizer.step.optimizer_step_parallel_cpu_support import (
    _encode_checked,
    _encode_q8_raw,
    _verify_parallel_step_variant,
)
from tests.optimizer.step.optimizer_step_support import (
    _GradientTable,
    _cpu_step_refusal,
    _current,
)

comptime _MULTI_BLOCK_ELEMENTS = 2317
comptime _EIGHT_BLOCK_ELEMENTS = 2048
comptime _QUIET_NAN_BITS = UInt32(0x7FC00000)
comptime _NEGATIVE_FINITE_BITS = UInt32(0xBF800000)
comptime _OVERFLOW_GRADIENT_BITS = UInt32(0x7F000000)


def _sample_moment_words(
    element_count: Int, second_moment: Bool
) -> List[UInt32]:
    var words = List[UInt32](capacity=element_count)
    for index in range(element_count):
        var magnitude = Float32((index % 97) + 1) * Float32(0.015625)
        var signed = -magnitude if (
            not second_moment and (index % 3 == 0)
        ) else magnitude
        words.append(bitcast[DType.uint32](signed))
    return words^


def _decode_checked(
    codes: List[UInt8],
    scales: List[UInt32],
    kind: OptimizerMomentKind,
) raises -> List[UInt32]:
    try:
        return _decode_q8(codes, scales, kind)
    except error:
        raise Error("decode_failed:" + error.identifier())


def _encode_status(
    values: List[UInt32],
    active: List[Bool],
    old_codes: List[UInt8],
    old_scales: List[UInt32],
) -> Int32:
    return _encode_q8_raw(
        values, OptimizerMomentKind.second, active, old_codes, old_scales
    ).status


def _validate_refusal(codes: List[UInt8], scales: List[UInt32]) -> String:
    try:
        _validate_q8(
            codes,
            scales,
            UInt64(len(codes)),
            OptimizerMomentKind.second,
        )
        return String("ok")
    except error:
        return error.identifier()


def _assert_single_block_q8_parity(
    values: List[UInt32],
    kind: OptimizerMomentKind,
    active_blocks: List[Bool],
    old_codes: List[UInt8],
    old_scales: List[UInt32],
    encoded_codes: List[UInt8],
    encoded_scales: List[UInt32],
    decoded: List[UInt32],
) raises:
    var total = len(values)
    for block in range(len(active_blocks)):
        var start = block * _Q8_BLOCK_SIZE
        var end = min(start + _Q8_BLOCK_SIZE, total)
        var slice_values = List[UInt32](capacity=end - start)
        var slice_old_codes = List[UInt8](capacity=end - start)
        for index in range(start, end):
            slice_values.append(values[index])
            slice_old_codes.append(old_codes[index])
        var expected = _encode_checked(
            slice_values,
            kind,
            [active_blocks[block]],
            slice_old_codes,
            [old_scales[block]],
        )
        var expected_decoded = _decode_checked(expected[0], expected[1], kind)
        assert_equal(encoded_scales[block], expected[1][0])
        for offset in range(end - start):
            assert_equal(encoded_codes[start + offset], expected[0][offset])
            assert_equal(decoded[start + offset], expected_decoded[offset])


def test_should_match_single_block_q8_codec_when_multi_block_codec_runs_in_parallel() raises:
    # Given: Ten-block moment buffers with mixed active and frozen blocks for both moment kinds.
    var block_count = _MULTI_BLOCK_ELEMENTS // _Q8_BLOCK_SIZE + 1
    for kind_index in range(2):
        var second_moment = kind_index == 1
        var kind = (
            OptimizerMomentKind.second if second_moment else OptimizerMomentKind.first
        )
        var zero_code = _q8_zero_code(Int32(1) if second_moment else Int32(0))
        var values = _sample_moment_words(_MULTI_BLOCK_ELEMENTS, second_moment)
        var active_blocks = List[Bool](capacity=block_count)
        var old_scales = List[UInt32](capacity=block_count)
        for block in range(block_count):
            active_blocks.append(block % 3 != 0)
            old_scales.append(bitcast[DType.uint32](Float32(0.5)))
        var old_codes = List[UInt8](
            length=_MULTI_BLOCK_ELEMENTS, fill=zero_code
        )
        for block in range(block_count):
            if not active_blocks[block]:
                old_codes[block * _Q8_BLOCK_SIZE] = UInt8(255)
        # When: The parallel multi-block encoder and decoder execute.
        var encoded = _encode_checked(
            values, kind, active_blocks, old_codes, old_scales
        )
        var decoded = _decode_checked(encoded[0], encoded[1], kind)
        # Then: Every block matches single-block encode and decode bit-for-bit.
        _assert_single_block_q8_parity(
            values,
            kind,
            active_blocks,
            old_codes,
            old_scales,
            encoded[0],
            encoded[1],
            decoded,
        )


def test_should_report_lowest_block_error_when_multi_block_q8_codec_has_multiple_failures() raises:
    # Given: Eight-block second-moment buffers and scales with faults in blocks 1 and 6.
    var block_count = _EIGHT_BLOCK_ELEMENTS // _Q8_BLOCK_SIZE
    var active = List[Bool](length=block_count, fill=True)
    var old_codes = List[UInt8](length=_EIGHT_BLOCK_ELEMENTS, fill=UInt8(0))
    var old_scales = List[UInt32](length=block_count, fill=UInt32(0))
    var invalid_first = _sample_moment_words(_EIGHT_BLOCK_ELEMENTS, True)
    invalid_first[_Q8_BLOCK_SIZE + 5] = _NEGATIVE_FINITE_BITS
    invalid_first[6 * _Q8_BLOCK_SIZE + 9] = _QUIET_NAN_BITS
    var nonfinite_first = _sample_moment_words(_EIGHT_BLOCK_ELEMENTS, True)
    nonfinite_first[_Q8_BLOCK_SIZE + 5] = _QUIET_NAN_BITS
    nonfinite_first[6 * _Q8_BLOCK_SIZE + 9] = _NEGATIVE_FINITE_BITS
    var scales_invalid_first = List[UInt32](length=block_count, fill=UInt32(0))
    scales_invalid_first[1] = _NEGATIVE_FINITE_BITS
    scales_invalid_first[6] = _QUIET_NAN_BITS
    var scales_nonfinite_first = List[UInt32](
        length=block_count, fill=UInt32(0)
    )
    scales_nonfinite_first[1] = _QUIET_NAN_BITS
    scales_nonfinite_first[6] = _NEGATIVE_FINITE_BITS
    # When: The parallel encoder and validator scan each multi-block buffer.
    assert_equal(
        _encode_status(invalid_first, active, old_codes, old_scales), Int32(2)
    )
    assert_equal(
        _encode_status(nonfinite_first, active, old_codes, old_scales), Int32(2)
    )
    var f32_bad_scales = List[Float32](capacity=block_count)
    for word in scales_invalid_first:
        f32_bad_scales.append(bitcast[DType.float32](word))
    assert_equal(
        cpu_validate_q8_moment(old_codes, f32_bad_scales, Int32(1), Int32(2)),
        Int32(2),
    )
    # Then: The block validator reports the strictly lowest failing block.
    assert_equal(
        _validate_refusal(old_codes, scales_invalid_first),
        "invalid_state_value",
    )
    assert_equal(
        _validate_refusal(old_codes, scales_nonfinite_first),
        "nonfinite_state_value",
    )


def test_should_match_sequential_step_when_multi_block_cpu_optimizer_runs_in_parallel() raises:
    # Given: A 65-block (16,625-element, 241-element partial final block) model with mixed cohorts.
    var model = _model(
        input_width=133, model_width=125, intermediate_width=3, output_width=2
    )
    var descriptor: ParameterShapeDescriptor
    try:
        var plan = ParameterShapePlan(model)
        descriptor = plan.descriptor_at(0)
    except error:
        raise Error("plan_failed:" + error.identifier())
    var mapping: _DeviceCohortMapping
    try:
        mapping = _device_cohort_mapping(model, descriptor)
    except error:
        raise Error("mapping_failed:" + error.identifier())
    # When: ModelTrainer[CpuOptimizerOps] runs in parallel for both optimizer variants.
    # Then: Every updated parameter word and moment word or q8 code matches the sequential law.
    _verify_parallel_step_variant(model, descriptor, mapping, False)
    _verify_parallel_step_variant(model, descriptor, mapping, True)


def test_should_refuse_multi_block_step_when_two_blocks_have_numerical_faults() raises:
    # Given: A 16-block model with NaN-gradient and overflow-update faults in blocks 1 and 10.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=65, output_width=64
    )
    var configuration = _optimizer_configuration("adamw32")
    var source = _source(model)
    var current = _current(model, source, configuration)
    var nan_first = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    nan_first._values[_Q8_BLOCK_SIZE + 7] = UInt64(_QUIET_NAN_BITS)
    nan_first._values[10 * _Q8_BLOCK_SIZE + 3] = UInt64(_OVERFLOW_GRADIENT_BITS)
    var overflow_first = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    overflow_first._values[_Q8_BLOCK_SIZE + 7] = UInt64(_OVERFLOW_GRADIENT_BITS)
    overflow_first._values[10 * _Q8_BLOCK_SIZE + 3] = UInt64(_QUIET_NAN_BITS)
    # When: ModelTrainer executes both dual-fault gradient sets across 16 blocks.
    var first_refusal = _cpu_step_refusal(
        model, configuration, source, nan_first, current, List[UInt64]()
    )
    var second_refusal = _cpu_step_refusal(
        model, configuration, source, overflow_first, current, List[UInt64]()
    )
    # Then: Both dual-fault orderings fail closed with non_finite.
    assert_equal(first_refusal, "optimizer:gradient_nonfinite_refused")
    assert_equal(second_refusal, "optimizer:gradient_nonfinite_refused")


def _digest_test_bytes(length: Int) -> List[UInt8]:
    var data = List[UInt8](capacity=length)
    for index in range(length):
        data.append(UInt8((index * 73 + 19) & 0xFF))
    return data^


def _reference_crc32_bytes(data: List[UInt8]) -> UInt32:
    var remainder = UInt32(0xFFFFFFFF)
    for index in range(len(data)):
        remainder = _crc32_byte(remainder, data[index])
    return remainder ^ UInt32(0xFFFFFFFF)


def _chunked_gf2_crc32_bytes(data: List[UInt8]) -> UInt32:
    var total = len(data)
    if total == 0:
        return UInt32(0)
    var num_chunks = (total + _CRC32_CHUNK_BYTES - 1) // _CRC32_CHUNK_BYTES
    var ptr = data.unsafe_ptr().as_imm().unsafe_origin_cast[ImmutAnyOrigin]()
    var acc = UInt32(0)
    for chunk_idx in range(num_chunks):
        var start = chunk_idx * _CRC32_CHUNK_BYTES
        var span = min(_CRC32_CHUNK_BYTES, total - start)
        var init = UInt32(0xFFFFFFFF) if chunk_idx == 0 else UInt32(0)
        var part = _crc32_host_raw_slice8(ptr.unsafe_offset(start), span, init)
        if chunk_idx == 0:
            acc = part
        elif span == _CRC32_CHUNK_BYTES:
            acc = _crc32_shift_chunk(acc) ^ part
        else:
            acc = _crc32_shift_zeros(acc, span) ^ part
    _ = len(data)
    return acc ^ UInt32(0xFFFFFFFF)


def test_should_match_scalar_sha256_when_accelerated_sha256_hashes_boundary_messages() raises:
    # Given: Byte messages spanning empty, sub-block, padding-boundary, and multi-block lengths.
    var lengths = [0, 1, 55, 56, 63, 64, 65, 127, 128, 129, 10000]
    # When: Accelerated SHA-256 and forced-scalar SHA-256 hash every message.
    for length in lengths:
        var message = _digest_test_bytes(length)
        var scalar = _Sha256Stream()
        scalar._use_shani = False
        scalar.update(message, len(message))
        var expected = scalar.finish_hex()
        var streamed = _Sha256Stream()
        var offset = 0
        while offset < len(message):
            var span = min(137, len(message) - offset)
            streamed.update_ptr(
                message.unsafe_ptr()
                .as_imm()
                .unsafe_origin_cast[ImmutAnyOrigin]()
                .unsafe_offset(offset),
                span,
            )
            offset += span
        _ = len(message)
        # Then: Whole-message and chunk-streamed accelerated digests match scalar bit-for-bit.
        assert_equal(_sha256_hex(message), expected)
        assert_equal(streamed.finish_hex(), expected)


def test_should_match_byte_crc32_when_slice8_gf2_and_parallel_cpu_hash_boundaries() raises:
    # Given: Byte arrays crossing 8-byte slice and 4096-byte GF(2) chunk boundaries plus FP32 tensors crossing 64 KiB.
    var byte_lengths = [0, 1, 7, 8, 9, 4095, 4096, 4097, 8192, 10000]
    var float_counts = [0, 1, 1024, 16384, 16385, 25000]
    # When: Slice-by-8, GF(2) chunked combine, and parallel CPU FP32 CRC-32 run.
    for length in byte_lengths:
        var message = _digest_test_bytes(length)
        var expected = _reference_crc32_bytes(message)
        # Then: Host slice-by-8 and ordered GF(2) combine match byte-by-byte CRC-32.
        assert_equal(_payload_crc32(message), expected)
        assert_equal(_chunked_gf2_crc32_bytes(message), expected)
    for count in float_counts:
        var floats = List[Float32](capacity=count)
        var raw_bytes = List[UInt8](capacity=count * 4)
        for index in range(count):
            var bits = UInt32(0x3F000000) ^ (UInt32(index) * UInt32(0x01010101))
            floats.append(bitcast[DType.float32](bits))
            raw_bytes.append(UInt8(bits))
            raw_bytes.append(UInt8(bits >> UInt32(8)))
            raw_bytes.append(UInt8(bits >> UInt32(16)))
            raw_bytes.append(UInt8(bits >> UInt32(24)))
        assert_equal(
            cpu_crc32_f32_parallel(floats), _reference_crc32_bytes(raw_bytes)
        )


@no_inline
def _cpuid_live_regs_probe(
    val0: UInt32, val1: UInt32, val2: UInt32, val3: UInt32
) -> Tuple[Bool, UInt32]:
    var detected = _cpuid_has_sha_ni()
    var tag = UInt32(1) if detected else UInt32(0)
    var checksum = (
        val0
        + val1 * UInt32(3)
        + val2 * UInt32(7)
        + val3 * UInt32(11)
        + tag * UInt32(17)
    )
    return (detected, checksum)


def _assert_fips_vector_both_paths(
    text: String, expected_hex: String, detected: Bool
) raises:
    var raw = text.as_bytes()
    var msg = List[UInt8](capacity=len(raw))
    for byte in raw:
        msg.append(byte)
    var accel = _Sha256Stream()
    assert_equal(accel._use_shani, detected)
    accel.update(msg, len(msg))
    var scalar = _Sha256Stream()
    scalar._use_shani = False
    scalar.update(msg, len(msg))
    assert_equal(accel.finish_hex(), expected_hex)
    assert_equal(scalar.finish_hex(), expected_hex)
    assert_equal(_sha256_hex(msg), expected_hex)


def test_should_match_fips_known_answers_and_preserve_registers_when_cpuid_dispatches_sha256() raises:
    # Given: Published FIPS 180-4 SHA-256 vectors and live values held across CPUID detection.
    var first = _cpuid_live_regs_probe(
        UInt32(101), UInt32(203), UInt32(307), UInt32(409)
    )
    var second = _cpuid_live_regs_probe(
        UInt32(0x13579BDF),
        UInt32(0x2468ACE0),
        UInt32(0x01020304),
        UInt32(0x55AA55AA),
    )
    # When: Both CPUID dispatch probes and accelerated vs forced-scalar FIPS vectors execute.
    var detected = first[0]
    var tag = UInt32(1) if detected else UInt32(0)
    # Then: Live registers survive CPUID intact and both SHA-256 paths match published FIPS vectors.
    assert_equal(second[0], detected)
    assert_equal(
        first[1],
        UInt32(101)
        + UInt32(203) * UInt32(3)
        + UInt32(307) * UInt32(7)
        + UInt32(409) * UInt32(11)
        + tag * UInt32(17),
    )
    assert_equal(
        second[1],
        UInt32(0x13579BDF)
        + UInt32(0x2468ACE0) * UInt32(3)
        + UInt32(0x01020304) * UInt32(7)
        + UInt32(0x55AA55AA) * UInt32(11)
        + tag * UInt32(17),
    )
    _assert_fips_vector_both_paths(
        "",
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        detected,
    )
    _assert_fips_vector_both_paths(
        "abc",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        detected,
    )
    _assert_fips_vector_both_paths(
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        detected,
    )
    _assert_fips_vector_both_paths(
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        + "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
        detected,
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
