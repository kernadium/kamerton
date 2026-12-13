"""The 24 shared q8 hard cases, read from the one canonical fixture, on the GPU block path.

Encode goes through the real 256-thread block kernel, so the threads' shared-memory
scale reduction and the per-element code are both exercised; decode goes through the
device program's per-element decode on the GPU.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_reset_adapter import (
    enqueue_max_gpu_decode_reset_q8_moment,
    enqueue_max_gpu_encode_reset_q8_moment,
)
from kamerton_mojo.engine._internal.max_gpu_q8_optimizer_adapter import (
    enqueue_max_gpu_encode_q8_moment,
)
from kamerton_mojo.engine.device_backend import (
    STATUS_NON_FINITE as _NON_FINITE_STATUS,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backend_ops import (
    gpu_upload_f32 as _upload_values,
    gpu_upload_scalars as _upload_scalars,
    gpu_upload_u8 as _upload_bytes,
)
from kamerton_mojo.optimizer import OptimizerMomentKind
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_payload
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_int32,
    _device_uint8_values,
)
from tests.optimizer.step.q8_hard_case_support import (
    _CASE_COUNT,
    _ENCODE_CASE_COUNT,
    _codes,
    _fixture_cases,
    _is_encode,
    _kind,
    _text,
    _word,
    _words,
)

comptime _BLOCK = 256
comptime _ENCODE_FAILURE_CODE = Int32(7)


struct _GpuCodebooks(Movable):
    var signed: List[DeviceBuffer[DType.uint8]]
    var unsigned: List[DeviceBuffer[DType.uint8]]

    def __init__(out self, context: DeviceContext) raises:
        self.signed = List[DeviceBuffer[DType.uint8]]()
        self.unsigned = List[DeviceBuffer[DType.uint8]]()
        self.signed.append(
            _upload_bytes(context, _q8_payload[_SIGNED_Q8_CODEBOOK_BITS]())
        )
        self.unsigned.append(
            _upload_bytes(context, _q8_payload[_UNSIGNED_Q8_CODEBOOK_BITS]())
        )


def _gpu_decoded_words(
    context: DeviceContext,
    mut codes_device: DeviceBuffer[DType.uint8],
    mut scales_device: DeviceBuffer[DType.float32],
    mut codebook: DeviceBuffer[DType.uint8],
) raises -> List[UInt32]:
    var decoded_device = context.enqueue_create_buffer[DType.float32](_BLOCK)
    # Decode the entire block without resetting any of its values.
    var selected = _upload_bytes(context, List[UInt8](length=_BLOCK, fill=0))
    var touched = _upload_bytes(context, [UInt8(1)])
    enqueue_max_gpu_decode_reset_q8_moment(
        context,
        codes_device,
        scales_device,
        codebook,
        selected,
        touched,
        decoded_device,
        _BLOCK,
    )
    var decoded_host = context.enqueue_create_host_buffer[DType.float32](_BLOCK)
    context.enqueue_copy(dst_buf=decoded_host, src_buf=decoded_device)
    context.synchronize()
    var words = List[UInt32](capacity=_BLOCK)
    for index in range(_BLOCK):
        words.append(bitcast[DType.uint32](decoded_host[index]))
    return words^


def test_should_encode_every_stored_block_when_q8_hard_cases_run_on_gpu() raises:
    # Given: The 18 encode blocks of the shared fixture and the authenticated codebooks.
    var context = open_max_gpu_device_context()
    var codebooks = _GpuCodebooks(context)
    var encode_count = 0
    for hard_case in _fixture_cases():
        if not _is_encode(hard_case):
            continue
        encode_count += 1
        var case_id = _text(hard_case, "id")
        var second_moment = _kind(hard_case) == OptimizerMomentKind.second
        var inputs = _words(hard_case, "input_words")
        assert_equal(len(inputs), _BLOCK, case_id)
        var input_host = context.enqueue_create_host_buffer[DType.float32](
            _BLOCK
        )
        var status_host = context.enqueue_create_host_buffer[DType.int32](1)
        status_host[0] = 0
        for index in range(_BLOCK):
            input_host[index] = bitcast[DType.float32](inputs[index])
        var input_device = context.enqueue_create_buffer[DType.float32](_BLOCK)
        var codes_device = context.enqueue_create_buffer[DType.uint8](_BLOCK)
        var scales_device = context.enqueue_create_buffer[DType.float32](1)
        var status_device = context.enqueue_create_buffer[DType.int32](1)
        context.enqueue_copy(dst_buf=input_device, src_buf=input_host)
        context.enqueue_copy(dst_buf=status_device, src_buf=status_host)
        # When: The GPU block kernel encodes the block (one thread per element,
        # the scale from the threads' shared reduction) and the GPU decodes it.
        if second_moment:
            enqueue_max_gpu_encode_q8_moment(
                context,
                input_device,
                codes_device,
                scales_device,
                codebooks.unsigned[0],
                True,
                status_device,
                _ENCODE_FAILURE_CODE,
            )
        else:
            enqueue_max_gpu_encode_q8_moment(
                context,
                input_device,
                codes_device,
                scales_device,
                codebooks.signed[0],
                False,
                status_device,
                _ENCODE_FAILURE_CODE,
            )
        var codes_host = context.enqueue_create_host_buffer[DType.uint8](_BLOCK)
        var scales_host = context.enqueue_create_host_buffer[DType.float32](1)
        context.enqueue_copy(dst_buf=status_host, src_buf=status_device)
        context.synchronize()
        # A refused encode need not have written any candidate bytes.
        assert_equal(status_host[0], Int32(0), case_id)
        context.enqueue_copy(dst_buf=codes_host, src_buf=codes_device)
        context.enqueue_copy(dst_buf=scales_host, src_buf=scales_device)
        var decoded: List[UInt32]
        if second_moment:
            decoded = _gpu_decoded_words(
                context, codes_device, scales_device, codebooks.unsigned[0]
            )
        else:
            decoded = _gpu_decoded_words(
                context, codes_device, scales_device, codebooks.signed[0]
            )
        var codes = List[UInt8](capacity=_BLOCK)
        for index in range(_BLOCK):
            codes.append(codes_host[index])
        # Then: Status, scale word, every code and every decoded word are canonical.
        assert_equal(
            bitcast[DType.uint32](scales_host[0]),
            _word(_text(hard_case, "expected_scale_word")),
            case_id,
        )
        assert_equal(codes, _codes(hard_case, "expected_codes"), case_id)
        assert_equal(
            decoded, _words(hard_case, "expected_decoded_words"), case_id
        )
    assert_equal(encode_count, _ENCODE_CASE_COUNT)


def test_should_decode_every_stored_block_when_q8_hard_cases_run_on_gpu() raises:
    # Given: All 24 blocks of the shared fixture, with their stored codes and scale word.
    var context = open_max_gpu_device_context()
    var codebooks = _GpuCodebooks(context)
    var cases = _fixture_cases()
    assert_equal(len(cases), _CASE_COUNT)
    for hard_case in cases:
        var case_id = _text(hard_case, "id")
        var is_encode = _is_encode(hard_case)
        var codes = _codes(
            hard_case, "expected_codes" if is_encode else "codes"
        )
        assert_equal(len(codes), _BLOCK, case_id)
        var scale_word = _word(
            _text(
                hard_case,
                "expected_scale_word" if is_encode else "scale_word",
            )
        )
        var codes_host = context.enqueue_create_host_buffer[DType.uint8](_BLOCK)
        var scales_host = context.enqueue_create_host_buffer[DType.float32](1)
        for index in range(_BLOCK):
            codes_host[index] = codes[index]
        scales_host[0] = bitcast[DType.float32](scale_word)
        var codes_device = context.enqueue_create_buffer[DType.uint8](_BLOCK)
        var scales_device = context.enqueue_create_buffer[DType.float32](1)
        context.enqueue_copy(dst_buf=codes_device, src_buf=codes_host)
        context.enqueue_copy(dst_buf=scales_device, src_buf=scales_host)
        # When: The device program decodes the stored block on the GPU.
        var decoded: List[UInt32]
        if _kind(hard_case) == OptimizerMomentKind.second:
            decoded = _gpu_decoded_words(
                context, codes_device, scales_device, codebooks.unsigned[0]
            )
        else:
            decoded = _gpu_decoded_words(
                context, codes_device, scales_device, codebooks.signed[0]
            )
        # Then: Every decoded word equals the stored canonical decoded word.
        assert_equal(
            decoded, _words(hard_case, "expected_decoded_words"), case_id
        )


def _assert_preset_failure_preserves_q8_buffers[reset_encoder: Bool]() raises:
    var context = open_max_gpu_device_context()
    var codebooks = _GpuCodebooks(context)
    # Two full blocks and a one-element tail. Every potential write differs
    # from the sentinels, including a byte-copy of the untouched reset block.
    var element_count = 2 * _BLOCK + 1
    var logical_moment = _upload_values(
        context, List[Float32](length=element_count, fill=Float32(1))
    )
    var expected_codes = List[UInt8](length=element_count, fill=UInt8(17))
    var scale_sentinel = Float32(3)
    var candidate_codes = _upload_bytes(context, expected_codes)
    var candidate_scales = _upload_values(
        context, List[Float32](length=3, fill=scale_sentinel)
    )
    var status = _upload_scalars[DType.int32](context, [_NON_FINITE_STATUS])
    comptime if reset_encoder:
        var prior_codes = _upload_bytes(
            context, List[UInt8](length=element_count, fill=UInt8(255))
        )
        var prior_scales = _upload_values(
            context, List[Float32](length=3, fill=Float32(2))
        )
        var touched_blocks = _upload_bytes(context, [UInt8(1), 0, 1])
        enqueue_max_gpu_encode_reset_q8_moment(
            context,
            logical_moment,
            prior_codes,
            prior_scales,
            candidate_codes,
            candidate_scales,
            codebooks.unsigned[0],
            touched_blocks,
            True,
            status,
            _ENCODE_FAILURE_CODE,
        )
    else:
        enqueue_max_gpu_encode_q8_moment(
            context,
            logical_moment,
            candidate_codes,
            candidate_scales,
            codebooks.unsigned[0],
            True,
            status,
            _ENCODE_FAILURE_CODE,
        )
    assert_equal(_device_int32(context, status), _NON_FINITE_STATUS)
    assert_equal(_device_uint8_values(context, candidate_codes), expected_codes)
    assert_equal(
        _device_fp32_bits(context, candidate_scales),
        List[UInt32](length=3, fill=bitcast[DType.uint32](scale_sentinel)),
    )


def test_should_preserve_q8_destinations_when_encoder_sees_a_prior_failure() raises:
    # Given: Three sentinel-backed candidate blocks and a preset update error.
    # When: The ordinary encoder sees that failure before reading its inputs.
    # Then: All codes, scales and the original error remain unchanged.
    _assert_preset_failure_preserves_q8_buffers[False]()


def test_should_preserve_q8_destinations_when_reset_encoder_sees_a_prior_failure() raises:
    # Given: Touched and untouched sentinel-backed blocks and a preset update error.
    # When: The reset encoder sees that failure before reading its inputs.
    # Then: All codes, scales and the original error remain unchanged.
    _assert_preset_failure_preserves_q8_buffers[True]()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
