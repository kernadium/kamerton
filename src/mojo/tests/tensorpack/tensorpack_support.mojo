"""Exact TensorPack framing mutations and typed reader/writer refusal fixtures."""

from std.testing import assert_equal
from tests.binary_fixture_words import (
    _write_little_endian_fixture_word as _write_unsigned_for_test,
)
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


comptime _FIRST_RECORD_DATA_TYPE_OFFSET = 34  # 32-byte header plus 2-byte name size.
comptime _UNKNOWN_DATA_TYPE_CODE = UInt8(
    9
)  # First code outside TENSORPACK-001 v1.
comptime _FIRST_RECORD_FLAGS_OFFSET = 36
comptime _FIRST_RECORD_ELEMENT_COUNT_OFFSET = 40
comptime _FIRST_RECORD_PAYLOAD_COUNT_OFFSET = 48
comptime _FIRST_RECORD_RESERVED_OFFSET = 60
comptime _FIRST_RECORD_SHAPE_OFFSET = 64
comptime _FIRST_RECORD_NAME_OFFSET = 72


def _test_budget() -> ResourceBudget:
    return ResourceBudget(UInt64(1 << 20), UInt32(32), UInt64(1 << 18))


def _hash_admitted(bytes: List[UInt8]) raises -> String:
    try:
        return hash_tensor_pack(bytes)
    except error:
        raise Error("unexpected_tensorpack_hash_refusal:" + error.identifier())


def _read_admitted(
    bytes: List[UInt8], identity: String, budget: ResourceBudget
) raises -> TensorPack:
    try:
        return read_tensor_pack(bytes, identity, budget)
    except error:
        raise Error("unexpected_tensorpack_read_refusal:" + error.identifier())


def _write_admitted(
    records: List[TensorRecord], budget: ResourceBudget
) raises -> List[UInt8]:
    try:
        return write_tensor_pack(records, budget)
    except error:
        raise Error("unexpected_tensorpack_write_refusal:" + error.identifier())


def _data_type_admitted(identifier: String) raises -> ElementDataType:
    try:
        return ElementDataType.from_identifier(identifier)
    except error:
        raise Error("unexpected_data_type_refusal:" + error.identifier())


def _record_admitted(
    name: String,
    data_type: ElementDataType,
    shape: List[UInt64],
    payload: List[UInt8],
) raises -> TensorRecord:
    try:
        return TensorRecord(name, data_type, shape, payload)
    except error:
        raise Error("unexpected_tensor_record_refusal:" + error.identifier())


def _find_admitted(pack: TensorPack, name: String) raises -> TensorRecord:
    try:
        return pack.find(name)
    except error:
        raise Error("unexpected_tensor_find_refusal:" + error.identifier())


def _records_admitted(pack: TensorPack) raises -> List[TensorRecord]:
    try:
        return pack.records()
    except error:
        raise Error("unexpected_tensor_records_refusal:" + error.identifier())


def _prefix(bytes: List[UInt8], byte_count: Int) raises -> List[UInt8]:
    var result = List[UInt8](capacity=byte_count)
    for index in range(byte_count):
        result.append(bytes[index])
    return result^


def _without_byte(bytes: List[UInt8], removed_index: Int) raises -> List[UInt8]:
    var result = List[UInt8](capacity=len(bytes) - 1)
    for index in range(len(bytes)):
        if index != removed_index:
            result.append(bytes[index])
    return result^


def _assert_read_refusal(
    case_id: String,
    bytes: List[UInt8],
    identity: String,
    budget: ResourceBudget,
    expected: TensorPackError,
) raises:
    var refused = False
    try:
        _ = read_tensor_pack(bytes, identity, budget)
    except error:
        refused = True
        if error != expected:
            raise Error(case_id + ":wrong_error:" + error.identifier())
        assert_equal(error.identifier(), expected.identifier())
    if not refused:
        raise Error(case_id + ":bytes_were_admitted")


def _assert_reauthenticated_format_refusal(
    case_id: String, bytes: List[UInt8]
) raises:
    _assert_read_refusal(
        case_id,
        bytes,
        _hash_admitted(bytes),
        _test_budget(),
        TensorPackError.invalid_format,
    )


def _assert_write_refusal(
    case_id: String,
    records: List[TensorRecord],
    budget: ResourceBudget,
    expected: TensorPackError,
) raises:
    var refused = False
    try:
        _ = write_tensor_pack(records, budget)
    except error:
        refused = True
        if error != expected:
            raise Error(case_id + ":wrong_error:" + error.identifier())
        assert_equal(error.identifier(), expected.identifier())
    if not refused:
        raise Error(case_id + ":records_were_admitted")


def _two_single_byte_record_bytes() raises -> List[UInt8]:
    var data_type = _data_type_admitted("uint8")
    var shape: List[UInt64] = [UInt64(1)]
    var payload: List[UInt8] = [UInt8(0)]
    var records = List[TensorRecord]()
    records.append(_record_admitted("a", data_type, shape, payload))
    records.append(_record_admitted("b", data_type, shape, payload))
    return _write_admitted(records, _test_budget())


@fieldwise_init
struct _ReaderStructuralMutations(Movable):
    var wrong_magic: List[UInt8]
    var version: List[UInt8]
    var minor_version: List[UInt8]
    var alignment: List[UInt8]
    var flags: List[UInt8]
    var record_flags: List[UInt8]
    var reserved: List[UInt8]
    var unknown_dtype: List[UInt8]
    var invalid_rank: List[UInt8]
    var invalid_utf8: List[UInt8]
    var grammar: List[UInt8]
    var unsorted_names: List[UInt8]
    var duplicate_names: List[UInt8]
    var arithmetic_overflow: List[UInt8]
    var zero_dimension: List[UInt8]
    var tensor_count_mismatch: List[UInt8]
    var element_count_mismatch: List[UInt8]
    var payload_count_mismatch: List[UInt8]
    var padding: List[UInt8]
    var misaligned_payload: List[UInt8]
    var header_truncation: List[UInt8]
    var payload_truncation: List[UInt8]
    var crc: List[UInt8]
    var trailing: List[UInt8]


def _reader_overflow_mutation(retained: List[UInt8]) -> List[UInt8]:
    var arithmetic_overflow = retained.copy()
    _write_unsigned_for_test(
        arithmetic_overflow, _FIRST_RECORD_ELEMENT_COUNT_OFFSET, UInt64.MAX, 8
    )
    _write_unsigned_for_test(
        arithmetic_overflow, _FIRST_RECORD_SHAPE_OFFSET, UInt64.MAX, 8
    )
    return arithmetic_overflow^


def _reader_structural_mutations(
    retained: List[UInt8],
) raises -> _ReaderStructuralMutations:
    var wrong_magic = retained.copy()
    wrong_magic[0] ^= 1
    var version = retained.copy()
    version[16] = 2
    var minor_version = retained.copy()
    minor_version[18] = 1
    var alignment = retained.copy()
    alignment[24] = 32
    var flags = retained.copy()
    flags[28] = 1
    var record_flags = retained.copy()
    record_flags[_FIRST_RECORD_FLAGS_OFFSET] = 1
    var reserved = retained.copy()
    reserved[_FIRST_RECORD_RESERVED_OFFSET] = 1
    var unknown_dtype = retained.copy()
    unknown_dtype[_FIRST_RECORD_DATA_TYPE_OFFSET] = _UNKNOWN_DATA_TYPE_CODE
    var invalid_rank = retained.copy()
    invalid_rank[35] = 9
    var invalid_utf8 = retained.copy()
    invalid_utf8[_FIRST_RECORD_NAME_OFFSET] = 255
    var grammar = retained.copy()
    grammar[_FIRST_RECORD_NAME_OFFSET] = 84
    var unsorted_names = _two_single_byte_record_bytes()
    unsorted_names[_FIRST_RECORD_NAME_OFFSET] = 122
    var duplicate_names = _two_single_byte_record_bytes()
    duplicate_names[169] = 97  # Derived second one-byte name offset.
    var arithmetic_overflow = _reader_overflow_mutation(retained)
    var zero_dimension = retained.copy()
    _write_unsigned_for_test(zero_dimension, _FIRST_RECORD_SHAPE_OFFSET, 0, 8)
    var tensor_count_mismatch = retained.copy()
    tensor_count_mismatch[20] = 2
    var element_count_mismatch = retained.copy()
    element_count_mismatch[_FIRST_RECORD_ELEMENT_COUNT_OFFSET] = 3
    var payload_count_mismatch = retained.copy()
    payload_count_mismatch[_FIRST_RECORD_PAYLOAD_COUNT_OFFSET] = 15
    var padding = retained.copy()
    padding[80] = 1
    var misaligned_payload = _without_byte(retained, 80)
    var header_truncation = _prefix(retained, 31)
    var payload_truncation = _prefix(retained, len(retained) - 1)
    var crc = retained.copy()
    crc[128] ^= 1
    var trailing = retained.copy()
    trailing.append(0)
    return _ReaderStructuralMutations(
        wrong_magic^,
        version^,
        minor_version^,
        alignment^,
        flags^,
        record_flags^,
        reserved^,
        unknown_dtype^,
        invalid_rank^,
        invalid_utf8^,
        grammar^,
        unsorted_names^,
        duplicate_names^,
        arithmetic_overflow^,
        zero_dimension^,
        tensor_count_mismatch^,
        element_count_mismatch^,
        payload_count_mismatch^,
        padding^,
        misaligned_payload^,
        header_truncation^,
        payload_truncation^,
        crc^,
        trailing^,
    )


def _assert_reader_resource_budgets(retained: List[UInt8]) raises:
    var identity = _hash_admitted(retained)
    _assert_read_refusal(
        "TPK_FILE_BUDGET",
        retained,
        identity,
        ResourceBudget(UInt64(len(retained) - 1), 32, UInt64(1 << 18)),
        TensorPackError.file_resource_budget_exceeded,
    )
    _assert_read_refusal(
        "TPK_TENSOR_COUNT_BUDGET",
        retained,
        identity,
        ResourceBudget(UInt64(len(retained)), 0, UInt64(1 << 18)),
        TensorPackError.tensor_count_resource_budget_exceeded,
    )
    _assert_read_refusal(
        "TPK_PAYLOAD_BUDGET",
        retained,
        identity,
        ResourceBudget(UInt64(len(retained)), 32, 15),
        TensorPackError.payload_resource_budget_exceeded,
    )
