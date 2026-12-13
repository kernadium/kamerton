"""BDD tests for the authenticated Mojo TensorPack v1 leaf."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.cryptography.sha256 import _Sha256Stream, _sha256_hex
from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.tensorpack import (
    hash_tensor_pack,
    read_tensor_pack,
    ResourceBudget,
    TensorPack,
    TensorPackError,
    TensorRecord,
    write_tensor_pack,
)
from kamerton_mojo.tensorpack.wire import _payload_crc32
from kamerton_mojo.tensorpack.encoding import (
    _TensorPackPayloadLayout,
    _tensor_pack_payload_layout,
)


from tests.tensorpack.tensorpack_known_answer import (
    _tensorpack_known_answer_bytes,
)
from tests.tensorpack.tensorpack_support import (
    _FIRST_RECORD_DATA_TYPE_OFFSET,
    _UNKNOWN_DATA_TYPE_CODE,
    _FIRST_RECORD_FLAGS_OFFSET,
    _FIRST_RECORD_ELEMENT_COUNT_OFFSET,
    _FIRST_RECORD_PAYLOAD_COUNT_OFFSET,
    _FIRST_RECORD_RESERVED_OFFSET,
    _FIRST_RECORD_SHAPE_OFFSET,
    _FIRST_RECORD_NAME_OFFSET,
    _test_budget,
    _hash_admitted,
    _read_admitted,
    _write_admitted,
    _data_type_admitted,
    _record_admitted,
    _find_admitted,
    _records_admitted,
    _prefix,
    _without_byte,
    _assert_read_refusal,
    _assert_reauthenticated_format_refusal,
    _assert_write_refusal,
    _two_single_byte_record_bytes,
    _reader_structural_mutations,
    _assert_reader_resource_budgets,
)
from tests.binary_fixture_words import (
    _write_little_endian_fixture_word as _write_unsigned_for_test,
)


def test_should_match_standard_checksums_when_known_messages_are_supplied() raises:
    # Given: The standard check message and the empty SHA-256 message.
    var check = String("123456789").as_bytes()
    var check_bytes = List[UInt8](capacity=len(check))
    for value in check:
        check_bytes.append(value)
    var empty = List[UInt8]()
    # When: Both dependency-free checksum implementations run.
    # Then: They agree with their published check values.
    assert_equal(_payload_crc32(check_bytes), UInt32(0xCBF43926))
    assert_equal(
        _sha256_hex(empty),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    )


def _pattern_message(length: Int) -> List[UInt8]:
    var bytes = List[UInt8](capacity=length)
    for index in range(length):
        bytes.append(UInt8(0x30 + (index % 64)))
    return bytes^


def _streamed_sha256_hex(message: List[UInt8], step: Int) raises -> String:
    var stream = _Sha256Stream()
    var offset = 0
    while offset < len(message):
        var count = min(step, len(message) - offset)
        var chunk = List[UInt8](capacity=count)
        for index in range(count):
            chunk.append(message[offset + index])
        stream.update(chunk, count)
        offset += count
    return stream.finish_hex()


def test_should_match_known_digests_when_sha256_stream_crosses_block_boundaries() raises:
    # Given: Exact 55-, 56- (FIPS 180-4), 64-, and 119-byte SHA-256 boundary messages and 30 UInt32 words.
    var message_55 = _pattern_message(55)
    var fips_text = String(
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
    ).as_bytes()
    var message_56 = List[UInt8](capacity=len(fips_text))
    for value in fips_text:
        message_56.append(value)
    var message_64 = _pattern_message(64)
    var message_119 = _pattern_message(119)
    var words = List[UInt64](capacity=30)
    var word_bytes = List[UInt8](capacity=120)
    for index in range(30):
        var word = UInt32(0x9E3779B9) * UInt32(index + 1)
        words.append(UInt64(word))
        word_bytes.append(UInt8(word))
        word_bytes.append(UInt8(word >> UInt32(8)))
        word_bytes.append(UInt8(word >> UInt32(16)))
        word_bytes.append(UInt8(word >> UInt32(24)))

    # When: Streaming SHA-256 digests are computed across partial chunks and word scratch buffers.
    var stream_words = _Sha256Stream()
    var scratch = List[UInt8](length=16, fill=0)
    stream_words.update_u32_words(scratch, words, len(words))
    var streamed_words_hex = stream_words.finish_hex()

    # Then: Streaming outputs match whole-buffer _sha256_hex and known-answer SHA-256 vectors.
    var expected_55 = (
        "82ea60b904f221aee687a3fbf1c16e07b95cc4a66a5396fbba94d5c0c39a7741"
    )
    var expected_56 = (
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    )
    var expected_64 = (
        "c42debc003290127e664a5c857c6e454cff4a7d512fcb8e5a942fb0d9c045e5f"
    )
    var expected_119 = (
        "bce78d12efa116f33b2b5ba05ff0e152caa4d1182eb309989a66fdda066eb0a2"
    )
    assert_equal(_sha256_hex(message_55), expected_55)
    assert_equal(_sha256_hex(message_56), expected_56)
    assert_equal(_sha256_hex(message_64), expected_64)
    assert_equal(_sha256_hex(message_119), expected_119)
    for step in [1, 7, 29, 64]:
        assert_equal(_streamed_sha256_hex(message_55, step), expected_55)
        assert_equal(_streamed_sha256_hex(message_56, step), expected_56)
        assert_equal(_streamed_sha256_hex(message_64, step), expected_64)
        assert_equal(_streamed_sha256_hex(message_119, step), expected_119)
    assert_equal(streamed_words_hex, _sha256_hex(word_bytes))


def test_should_refuse_nonzero_magic_padding_when_header_is_authenticated() raises:
    # Given: an admitted empty pack whose exact tag is followed by four zero bytes.
    var records = List[TensorRecord]()
    var canonical = _write_admitted(records, _test_budget())
    assert_equal(len(canonical), 32)
    var prefix = String("kamerton_tpk").as_bytes()
    for index in range(12):
        assert_equal(canonical[index], prefix[index])
    var admitted = _read_admitted(
        canonical, _hash_admitted(canonical), _test_budget()
    )
    assert_equal(len(_records_admitted(admitted)), 0)

    # When: each padding byte alone becomes nonzero under matching authentication.
    for offset in range(12, 16):
        assert_equal(canonical[offset], UInt8(0))
        var mutated = canonical.copy()
        mutated[offset] = 1
        # Then: correct prefix text cannot bypass any of the four byte comparisons.
        _assert_reauthenticated_format_refusal(
            "TPK_NONZERO_MAGIC_PADDING", mutated
        )


def test_should_match_existing_writer_when_resident_payload_layout_is_overlaid() raises:
    # Given: Reverse source order, asymmetric record sizes and known canonical alignment.
    var fp32 = _data_type_admitted("fp32")
    var records = List[TensorRecord]()
    records.append(
        _record_admitted(
            "b", fp32, [UInt64(2)], [UInt8(0), 0, 0, 0, 0, 0, 0, 0]
        )
    )
    records.append(
        _record_admitted("a", fp32, [UInt64(1)], [UInt8(0), 0, 0, 0])
    )
    var layout: _TensorPackPayloadLayout
    try:
        layout = _tensor_pack_payload_layout(records, _test_budget())
    except error:
        raise Error("unexpected_resident_layout_refusal:" + error.identifier())
    assert_equal(layout.payload_offsets, [Int(192), Int(128)])
    assert_equal(layout.crc_offsets, [Int(156), Int(56)])
    var payload_b: List[UInt8] = [
        UInt8(0),
        UInt8(0),
        UInt8(128),
        UInt8(63),
        UInt8(0),
        UInt8(0),
        UInt8(0),
        UInt8(192),
    ]
    var payload_a: List[UInt8] = [UInt8(0), UInt8(0), UInt8(128), UInt8(63)]
    # When: Exact payload words and their CRCs overlay the resident writer layout.
    for index in range(len(payload_b)):
        layout.template[layout.payload_offsets[0] + index] = payload_b[index]
    for index in range(len(payload_a)):
        layout.template[layout.payload_offsets[1] + index] = payload_a[index]
    _write_unsigned_for_test(
        layout.template,
        layout.crc_offsets[0],
        UInt64(_payload_crc32(payload_b)),
        4,
    )
    _write_unsigned_for_test(
        layout.template,
        layout.crc_offsets[1],
        UInt64(_payload_crc32(payload_a)),
        4,
    )
    var expected_records = List[TensorRecord]()
    expected_records.append(_record_admitted("b", fp32, [UInt64(2)], payload_b))
    expected_records.append(_record_admitted("a", fp32, [UInt64(1)], payload_a))
    # Then: The complete current file identity equals an independent ordinary writer invocation.
    assert_equal(
        layout.template, _write_admitted(expected_records, _test_budget())
    )


def test_should_match_frozen_dtype_codes_when_semantic_types_are_encoded() raises:
    # Given: Every row in the closed TensorPack v1 dtype-code table.
    var identifiers = [
        "fp32",
        "fp64",
        "fp16",
        "bf16",
        "uint8",
        "int8",
        "uint32",
        "uint64",
    ]
    var observed_codes = List[UInt8]()
    var observed_identifiers = List[String]()
    # When: Each semantic dtype crosses the public TensorPack encode/decode boundary.
    for index in range(len(identifiers)):
        var data_type = _data_type_admitted(identifiers[index])
        var payload = List[UInt8](capacity=data_type.byte_count())
        for _ in range(data_type.byte_count()):
            payload.append(0)
        var shape: List[UInt64] = [UInt64(1)]
        var records = List[TensorRecord]()
        records.append(_record_admitted("value", data_type, shape, payload))
        var encoded = _write_admitted(records, _test_budget())
        observed_codes.append(encoded[_FIRST_RECORD_DATA_TYPE_OFFSET])
        observed_identifiers.append(
            _find_admitted(
                _read_admitted(
                    encoded, _hash_admitted(encoded), _test_budget()
                ),
                "value",
            )
            .element_data_type()
            .identifier()
        )
    # Then: Every wire code and decoded semantic identity matches the frozen table.
    for index in range(len(identifiers)):
        if observed_codes[index] != UInt8(index + 1):
            raise Error("tensorpack_dtype_code_" + identifiers[index])
        if observed_identifiers[index] != identifiers[index]:
            raise Error("tensorpack_dtype_identity_" + identifiers[index])


def test_should_round_trip_exact_bytes_when_known_answer_tensorpack_is_admitted() raises:
    # Given: The literal 144-byte wire KAT and this invocation's payload identity.
    var retained = _tensorpack_known_answer_bytes()
    var identity = _hash_admitted(retained)
    # When: The complete object is authenticated, decoded, and re-encoded.
    var pack = _read_admitted(retained, identity, _test_budget())
    var target = _find_admitted(pack, "target")
    var encoded = _write_admitted(_records_admitted(pack), _test_budget())
    # Then: Typed metadata and the complete canonical byte sequence agree.
    assert_equal(_hash_admitted(retained), identity)
    assert_equal(target.element_data_type().identifier(), "uint32")
    var target_shape = target.shape()
    var target_payload = target.payload()
    assert_equal(target_shape[0], UInt64(4))
    assert_equal(len(target_payload), 16)
    assert_equal(encoded, retained)


def test_should_refuse_authentication_when_digest_is_invalid_or_mismatched() raises:
    # Given: The known-answer bytes with invalid and mismatched external digests.
    var retained = _tensorpack_known_answer_bytes()
    # When: Each digest crosses the complete-file authentication boundary.
    _assert_read_refusal(
        "TPK_EXPECTED_SHA_INVALID",
        retained,
        "not-a-sha256",
        _test_budget(),
        TensorPackError.invalid_expected_sha256,
    )
    _assert_read_refusal(
        "TPK_COMPLETE_SHA_MISMATCH",
        retained,
        String("f") * 64,
        _test_budget(),
        TensorPackError.complete_file_sha256_mismatch,
    )
    # Then: Digest syntax and value have distinct stable typed identities.
    assert_equal(
        TensorPackError.invalid_expected_sha256.identifier(),
        "invalid_expected_sha256",
    )


def test_should_refuse_noncanonical_structure_when_records_are_constructed() raises:
    # Given: A valid numeric segment, a mixed numeric segment, and reversed order.
    var one_byte: List[UInt8] = [UInt8(0)]
    var one_shape: List[UInt64] = [UInt64(1)]
    var data_type = _data_type_admitted("uint8")
    var numeric_segment = _record_admitted(
        "tensor.12", data_type, one_shape, one_byte
    )
    var record_refused = False
    try:
        _ = TensorRecord(
            "tensor.1x",
            data_type,
            one_shape,
            one_byte,
        )
    except error:
        record_refused = True
        if error != TensorPackError.invalid_tensor_record:
            raise Error(
                "TPK_RECORD_CONSTRUCTOR:wrong_error:" + error.identifier()
            )
        assert_equal(error.identifier(), "invalid_tensor_record")
    var records = List[TensorRecord]()
    records.append(_record_admitted("z", data_type, one_shape, one_byte))
    records.append(_record_admitted("a", data_type, one_shape, one_byte))
    # When: Each structure is constructed through its validated value type.
    # Then: The public value types reject both noncanonical structures.
    var pack_refused = False
    try:
        _ = TensorPack(records^)
    except error:
        pack_refused = True
        if error != TensorPackError.invalid_tensor_pack_order:
            raise Error(
                "TPK_PACK_CONSTRUCTOR:wrong_error:" + error.identifier()
            )
        assert_equal(error.identifier(), "invalid_tensor_pack_order")
    if not record_refused or not pack_refused:
        raise Error("TPK_TYPED_CONSTRUCTORS:invalid_value_was_admitted")
    assert_equal(numeric_segment.name(), "tensor.12")


def test_should_refuse_typed_when_requested_tensor_is_absent() raises:
    # Given: A valid TensorPack containing only the known-answer target tensor.
    var retained = _tensorpack_known_answer_bytes()
    var pack = _read_admitted(
        retained,
        _hash_admitted(retained),
        _test_budget(),
    )
    # When: The public find boundary receives a canonical absent name.
    var refused = False
    try:
        _ = pack.find("absent")
    except error:
        refused = True
        if error != TensorPackError.tensor_not_found:
            raise Error("TPK_FIND:wrong_error:" + error.identifier())
        assert_equal(error.identifier(), "tensor_not_found")
    # Then: The stable typed identity is observable without parsing text.
    if not refused:
        raise Error("TPK_FIND:absent_tensor_was_returned")


def test_should_refuse_each_reader_rejection_when_mutation_is_reauthenticated() raises:
    # Given: One adjacent authenticated mutation for every reader-rejection row.
    var retained = _tensorpack_known_answer_bytes()
    var mutations = _reader_structural_mutations(retained)
    # When: All 17 TENSORPACK-001 rows cross the public read boundary.
    _assert_reauthenticated_format_refusal(
        "TPK_WRONG_MAGIC", mutations.wrong_magic
    )
    _assert_reauthenticated_format_refusal(
        "TPK_UNSUPPORTED_VERSION", mutations.version
    )
    _assert_reauthenticated_format_refusal(
        "TPK_UNSUPPORTED_MINOR_VERSION", mutations.minor_version
    )
    _assert_reauthenticated_format_refusal(
        "TPK_ALIGNMENT_NOT_64", mutations.alignment
    )
    _assert_reauthenticated_format_refusal("TPK_UNKNOWN_FLAGS", mutations.flags)
    _assert_reauthenticated_format_refusal(
        "TPK_UNKNOWN_RECORD_FLAGS", mutations.record_flags
    )
    _assert_reauthenticated_format_refusal(
        "TPK_RESERVED_BITS", mutations.reserved
    )
    _assert_reauthenticated_format_refusal(
        "TPK_UNKNOWN_DTYPE", mutations.unknown_dtype
    )
    _assert_reauthenticated_format_refusal(
        "TPK_INVALID_RANK", mutations.invalid_rank
    )
    _assert_reauthenticated_format_refusal(
        "TPK_INVALID_UTF8", mutations.invalid_utf8
    )
    _assert_reauthenticated_format_refusal(
        "TPK_NAME_GRAMMAR", mutations.grammar
    )
    _assert_reauthenticated_format_refusal(
        "TPK_UNSORTED_NAMES", mutations.unsorted_names
    )
    _assert_reauthenticated_format_refusal(
        "TPK_DUPLICATE_NAMES", mutations.duplicate_names
    )
    _assert_reauthenticated_format_refusal(
        "TPK_CHECKED_ARITHMETIC_OVERFLOW", mutations.arithmetic_overflow
    )
    _assert_reauthenticated_format_refusal(
        "TPK_ZERO_DIMENSION", mutations.zero_dimension
    )
    _assert_reauthenticated_format_refusal(
        "TPK_TENSOR_COUNT_MISMATCH", mutations.tensor_count_mismatch
    )
    _assert_reauthenticated_format_refusal(
        "TPK_ELEMENT_COUNT_MISMATCH", mutations.element_count_mismatch
    )
    _assert_reauthenticated_format_refusal(
        "TPK_PAYLOAD_COUNT_MISMATCH", mutations.payload_count_mismatch
    )
    _assert_reauthenticated_format_refusal(
        "TPK_NONZERO_PADDING", mutations.padding
    )
    _assert_reauthenticated_format_refusal(
        "TPK_MISALIGNED_PAYLOAD", mutations.misaligned_payload
    )
    _assert_reauthenticated_format_refusal(
        "TPK_HEADER_TRUNCATED", mutations.header_truncation
    )
    _assert_reauthenticated_format_refusal(
        "TPK_PAYLOAD_TRUNCATED", mutations.payload_truncation
    )
    _assert_reauthenticated_format_refusal("TPK_CRC_MISMATCH", mutations.crc)
    _assert_reauthenticated_format_refusal(
        "TPK_TRAILING_BYTES", mutations.trailing
    )

    _assert_reader_resource_budgets(retained)
    # Then: Structural rows are typed format errors; all budget subtypes stay distinct.
    assert_equal(TensorPackError.invalid_format.identifier(), "invalid_format")


def test_should_preserve_encode_and_budget_identities_when_writer_refuses() raises:
    # Given: A duplicate record request and one undersized ceiling per budget axis.
    var retained = _tensorpack_known_answer_bytes()
    var pack = _read_admitted(
        retained, _hash_admitted(retained), _test_budget()
    )
    var records = _records_admitted(pack)
    var duplicate_records = _records_admitted(pack)
    duplicate_records.append(_find_admitted(pack, "target"))
    # When: The canonical writer validates and plans before allocating output.
    _assert_write_refusal(
        "TPK_WRITE_DUPLICATE_NAME",
        duplicate_records,
        _test_budget(),
        TensorPackError.invalid_encode_request,
    )
    _assert_write_refusal(
        "TPK_WRITE_FILE_BUDGET",
        records,
        ResourceBudget(143, 32, UInt64(1 << 18)),
        TensorPackError.file_resource_budget_exceeded,
    )
    _assert_write_refusal(
        "TPK_WRITE_COUNT_BUDGET",
        records,
        ResourceBudget(UInt64(1 << 20), 0, UInt64(1 << 18)),
        TensorPackError.tensor_count_resource_budget_exceeded,
    )
    _assert_write_refusal(
        "TPK_WRITE_PAYLOAD_BUDGET",
        records,
        ResourceBudget(UInt64(1 << 20), 32, 15),
        TensorPackError.payload_resource_budget_exceeded,
    )
    # Then: Writer refusals retain distinct encode, budget, and allocation identities.
    assert_equal(
        TensorPackError.encoded_buffer_allocation_failed.identifier(),
        "encoded_buffer_allocation_failed",
    )
    assert_equal(
        TensorPackError.decoded_buffer_allocation_failed.identifier(),
        "decoded_buffer_allocation_failed",
    )
    assert_equal(
        TensorPackError.hash_buffer_allocation_failed.identifier(),
        "hash_buffer_allocation_failed",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
