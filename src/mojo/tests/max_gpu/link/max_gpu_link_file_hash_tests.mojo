"""Focused CPU file-stream controls; no MAX/device library import or query."""

from std.ffi import external_call
from std.sys import get_defined_string
from std.testing import assert_equal, TestSuite
from kamerton_mojo.cryptography.sha256 import _Sha256Stream, _sha256_hex
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    _hash_open_link_fd,
)


def _stream_text(text: String, width: Int) raises -> String:
    var bytes = List(text.as_bytes())
    var stream = _Sha256Stream()
    for start in range(0, len(bytes), width):
        var part = List[UInt8]()
        for index in range(start, min(start + width, len(bytes))):
            part.append(bytes[index])
        stream.update(part, len(part))
    return stream.finish_hex()


def test_should_match_fips_digests_when_transport_partitions_message() raises:
    # Given: independent empty/abc/two-block FIPS180-4 answer bytes.
    var messages: List[String] = [
        "",
        "abc",
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
    ]
    var expected: List[String] = [
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
    ]
    for index in range(len(messages)):
        for width in [1, 7, 31, 64, 65536]:
            print("FIPS_STREAM_CASE", index, "chunk", width)
            # When: the same message arrives in distinct bounded partitions.
            var actual = _stream_text(messages[index], width)
            # Then: exact byte-count padding and the known digest are unchanged.
            assert_equal(actual, expected[index])


def test_should_match_existing_digest_when_chunks_cross_compression_boundaries() raises:
    # Given: a longer binary-neutral message spanning partial and full blocks.
    var message = String("stream-boundary-fixture|") * 4097
    var expected = _sha256_hex(List(message.as_bytes()))
    for width in [63, 64, 65, 1023, 65536]:
        print("STREAM_BOUNDARY_CASE", width)
        # When: transport chunks end on either side of a64-byte boundary.
        var actual = _stream_text(message, width)
        # Then: the original complete-message primitive and stream agree.
        assert_equal(actual, expected)


# contract: the ordinary 128MiB output-file bound. The stream must hash a file
# beyond it with its fixed 64KiB buffer; a smaller fixture would not test that.
comptime _OUTPUT_FILE_BOUND_BYTES = UInt64(128 * 1024 * 1024)


def _fixture_byte_count() raises -> UInt64:
    # stat measured the fixture when src/mojo/Makefile built this test.
    var byte_count = UInt64(
        Int(String(get_defined_string["KAMERTON_STREAM_HASH_FILE_BYTES"]()))
    )
    if byte_count <= _OUTPUT_FILE_BOUND_BYTES:
        raise Error("host_stream_fixture_not_above_128mib")
    return byte_count


def _fixture_sha256() raises -> String:
    # sha256sum measured the fixture when src/mojo/Makefile built this test.
    var digest = String(
        get_defined_string["KAMERTON_STREAM_HASH_FILE_SHA256"]()
    )
    if digest.byte_length() != 64:
        raise Error("host_stream_fixture_digest_unavailable")
    return digest


def _large_file_digest(budget: UInt64, expected_size: UInt64) raises -> String:
    var path = String(get_defined_string["KAMERTON_STREAM_HASH_FILE"]())
    var fd = external_call["kamerton_mojo_fs_open_read", Int32](
        path.as_c_string_span().ptr(),
    )
    if fd < 0:
        raise Error("host_stream_fixture_file_unavailable")
    var sha: String
    try:
        sha = _hash_open_link_fd(fd, expected_size, budget)
    except error:
        _ = external_call["kamerton_mojo_fs_close", Int32](fd)
        raise Error(error.message())
    if external_call["kamerton_mojo_fs_close", Int32](fd) != 0:
        raise Error("host_stream_fixture_close_failed")
    return sha


def test_should_hash_complete_file_when_extent_exceeds_128mib() raises:
    # Given: an actual file above 128MiB; no DSO is loaded/executed.
    var byte_count = _fixture_byte_count()
    # When: transport uses only its fixed 64KiB buffer under an exact byte budget.
    var actual = _large_file_digest(byte_count, byte_count)
    # Then: every byte contributes to the digest sha256sum measured independently.
    assert_equal(actual, _fixture_sha256())


def test_should_refuse_file_when_byte_budget_or_extent_is_invalid() raises:
    # Given: three explicit invalid admission rows for the same actual file.
    var byte_count = _fixture_byte_count()
    var budgets: List[UInt64] = [0, byte_count - 1, byte_count]
    var extents: List[UInt64] = [byte_count, byte_count, byte_count - 1]
    var reasons: List[String] = [
        "max_link_file_byte_budget_or_fd_invalid",
        "max_link_file_byte_budget_or_fd_invalid",
        "max_link_file_extent_changed",
    ]
    for index in range(3):
        print("STREAM_FILE_REFUSAL_CASE", index)
        var refusal = String()
        # When: a missing or short byte budget, or a wrong extent, is supplied.
        try:
            _ = _large_file_digest(budgets[index], extents[index])
        except error:
            refusal = String(error)
        # Then: each row is refused for its own reason; no bytes are admitted.
        assert_equal(refusal, reasons[index])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
