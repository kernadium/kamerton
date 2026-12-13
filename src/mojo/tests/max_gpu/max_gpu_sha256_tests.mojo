"""Physical BDD KATs for the device-side generation-receipt hash and chunked CRC."""

from max.gpu.host import DeviceContext
from std.testing import assert_equal, TestSuite

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.engine._internal.max_gpu_gradient_identity_adapter import (
    enqueue_max_gpu_gradient_payload_crc_chunked,
    max_gpu_crc_chunk_count,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_sha256_launch import (
    enqueue_max_gpu_sha256,
)
from kamerton_mojo.tensorpack.crc32 import _crc32_byte


def _gpu_sha256_hex(bytes: List[UInt8]) raises -> String:
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("max_gpu_sha256:unsupported_backend")
    var host = context.enqueue_create_host_buffer[DType.uint8](len(bytes))
    var message = context.enqueue_create_buffer[DType.uint8](len(bytes))
    var digest = context.enqueue_create_buffer[DType.uint8](32)
    var result = context.enqueue_create_host_buffer[DType.uint8](32)
    context.synchronize()
    for index in range(len(bytes)):
        host[index] = bytes[index]
    context.enqueue_copy(dst_buf=message, src_buf=host)
    enqueue_max_gpu_sha256(context, message, digest)
    context.enqueue_copy(dst_buf=result, src_buf=digest)
    context.synchronize()
    var alphabet = String("0123456789abcdef").as_bytes()
    var encoded = List[UInt8](capacity=64)
    for index in range(32):
        var value = result[index]
        encoded.append(alphabet[Int(value >> UInt8(4))])
        encoded.append(alphabet[Int(value & UInt8(0x0F))])
    return String(from_utf8=encoded)


def _gpu_chunked_crc32(
    context: DeviceContext, payload: List[UInt8]
) raises -> UInt32:
    var crc_offset = 16
    var payload_offset = 32
    var total_bytes = payload_offset + len(payload) + 8
    var host_in = context.enqueue_create_host_buffer[DType.uint8](total_bytes)
    var host_out = context.enqueue_create_host_buffer[DType.uint8](total_bytes)
    var device_msg = context.enqueue_create_buffer[DType.uint8](total_bytes)
    var chunk_cap = max(1, max_gpu_crc_chunk_count(len(payload)))
    var chunk_crcs = context.enqueue_create_buffer[DType.uint32](chunk_cap)
    context.synchronize()
    for index in range(total_bytes):
        host_in[index] = UInt8(0xA5)
    for index in range(4):
        host_in[crc_offset + index] = UInt8(0)
    for index in range(len(payload)):
        host_in[payload_offset + index] = payload[index]
    context.enqueue_copy(dst_buf=device_msg, src_buf=host_in)
    enqueue_max_gpu_gradient_payload_crc_chunked(
        context,
        device_msg,
        chunk_crcs,
        payload_offset,
        len(payload),
        crc_offset,
        64,
    )
    context.enqueue_copy(dst_buf=host_out, src_buf=device_msg)
    context.synchronize()
    return (
        UInt32(host_out[crc_offset])
        | (UInt32(host_out[crc_offset + 1]) << UInt32(8))
        | (UInt32(host_out[crc_offset + 2]) << UInt32(16))
        | (UInt32(host_out[crc_offset + 3]) << UInt32(24))
    )


def _reference_crc32(payload: List[UInt8]) -> UInt32:
    var remainder = UInt32(0xFFFFFFFF)
    for index in range(len(payload)):
        remainder = _crc32_byte(remainder, payload[index])
    return remainder ^ UInt32(0xFFFFFFFF)


def test_should_match_fips_known_answers_when_physical_gpu_hashes_empty_and_abc() raises:
    # Given: The two boundary messages retained by the family SHA primitive.
    var empty = List[UInt8]()
    var abc = List[UInt8](String("abc").as_bytes())
    # When: The scalar device receipt hashes both exact byte strings.
    var empty_digest = _gpu_sha256_hex(empty)
    var abc_digest = _gpu_sha256_hex(abc)
    # Then: Both FIPS-known answers and the independent family route agree.
    assert_equal(
        empty_digest,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )
    assert_equal(
        abc_digest,
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
    )
    assert_equal(empty_digest, _sha256_hex(empty))
    assert_equal(abc_digest, _sha256_hex(abc))


def test_should_match_byte_crc32_when_physical_gpu_runs_chunked_gf2_crc() raises:
    # Given: Payloads spanning empty, single-chunk, exact 4096-byte, and multi-chunk boundaries.
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("max_gpu_sha256:unsupported_backend")
    var lengths = [0, 1, 7, 4095, 4096, 4097, 8192, 20000]
    # When: The physical GPU executes ordered parallel chunked GF(2) CRC-32 completion.
    for length in lengths:
        var payload = List[UInt8](capacity=length)
        for index in range(length):
            payload.append(UInt8((index * 131 + 17) & 0xFF))
        var actual = _gpu_chunked_crc32(context, payload)
        # Then: The little-endian CRC written into the framed message matches byte-by-byte CRC-32.
        assert_equal(actual, _reference_crc32(payload))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
