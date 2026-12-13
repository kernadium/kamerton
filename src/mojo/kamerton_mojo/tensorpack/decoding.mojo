"""Source-private authenticated TensorPack v1 decoding."""

from std.collections import List

from kamerton_mojo.data_type import ElementDataType
from kamerton_mojo.tensorpack.element_data_type import (
    _parse_element_data_type,
)
from kamerton_mojo.tensorpack.errors import TensorPackError
from kamerton_mojo.tensorpack.records import (
    _name_less,
    ResourceBudget,
    TensorPack,
    TensorRecord,
)
from kamerton_mojo.tensorpack.wire import (
    _checked_add_typed,
    _padding_for,
    _payload_crc32,
    _read_unsigned_typed,
    _require_budget_typed,
    _FILE_HEADER_BYTES,
    _MAGIC,
    _PAYLOAD_ALIGNMENT,
    _RECORD_HEADER_BYTES,
)


def _read_file_header(
    bytes: List[UInt8], budget: ResourceBudget
) raises TensorPackError -> UInt64:
    if len(bytes) < _FILE_HEADER_BYTES:
        raise TensorPackError.invalid_format
    var magic = String(_MAGIC).as_bytes()
    for index in range(16):
        if bytes[index] != magic[index]:
            raise TensorPackError.invalid_format
    var major = _read_unsigned_typed(bytes, 16, 2)
    var minor = _read_unsigned_typed(bytes, 18, 2)
    if major != 1 or minor != 0:
        raise TensorPackError.invalid_format
    var declared_count = _read_unsigned_typed(bytes, 20, 4)
    _require_budget_typed(UInt64(len(bytes)), declared_count, 0, budget)
    if _read_unsigned_typed(bytes, 24, 4) != _PAYLOAD_ALIGNMENT:
        raise TensorPackError.invalid_format
    if _read_unsigned_typed(bytes, 28, 4) != 0:
        raise TensorPackError.invalid_format
    if declared_count > UInt64(
        (len(bytes) - _FILE_HEADER_BYTES) // _RECORD_HEADER_BYTES
    ):
        raise TensorPackError.invalid_format
    return declared_count


@fieldwise_init
struct _RecordHeader(ImplicitlyCopyable):
    var name_size: UInt64
    var data_type_code: UInt8
    var rank: UInt64
    var element_count: UInt64
    var payload_size: UInt64
    var crc: UInt32
    var next_offset: Int


def _read_record_header(
    bytes: List[UInt8], offset: Int
) raises TensorPackError -> _RecordHeader:
    var name_size = _read_unsigned_typed(bytes, offset, 2)
    var data_type_code = UInt8(_read_unsigned_typed(bytes, offset + 2, 1))
    var rank = _read_unsigned_typed(bytes, offset + 3, 1)
    if name_size == 0 or name_size > 512 or rank > 8:
        raise TensorPackError.invalid_format
    if _read_unsigned_typed(bytes, offset + 4, 4) != 0:
        raise TensorPackError.invalid_format
    var element_count = _read_unsigned_typed(bytes, offset + 8, 8)
    var payload_size = _read_unsigned_typed(bytes, offset + 16, 8)
    var crc = UInt32(_read_unsigned_typed(bytes, offset + 24, 4))
    if _read_unsigned_typed(bytes, offset + 28, 4) != 0:
        raise TensorPackError.invalid_format
    return _RecordHeader(
        name_size,
        data_type_code,
        rank,
        element_count,
        payload_size,
        crc,
        offset + _RECORD_HEADER_BYTES,
    )


@fieldwise_init
struct _DecodedShape(Movable):
    var shape: List[UInt64]
    var element_count: UInt64
    var next_offset: Int


def _read_shape(
    bytes: List[UInt8], offset: Int, rank: UInt64
) raises TensorPackError -> _DecodedShape:
    var current = offset
    var shape = List[UInt64](capacity=Int(rank))
    var element_count = UInt64(1)
    for _ in range(Int(rank)):
        var dimension = _read_unsigned_typed(bytes, current, 8)
        current += 8
        if dimension == 0 or element_count > UInt64.MAX // dimension:
            raise TensorPackError.invalid_format
        element_count *= dimension
        shape.append(dimension)
    return _DecodedShape(shape^, element_count, current)


@fieldwise_init
struct _DecodedRecord(Movable):
    var record: TensorRecord
    var next_offset: Int
    var total_payload_bytes: UInt64


def _read_record_payload(
    bytes: List[UInt8],
    mut current: Int,
    payload_size: UInt64,
    crc: UInt32,
) raises TensorPackError -> List[UInt8]:
    var padding = _padding_for(UInt64(current))
    if padding > UInt64(len(bytes) - current):
        raise TensorPackError.invalid_format
    for _ in range(Int(padding)):
        if bytes[current] != 0:
            raise TensorPackError.invalid_format
        current += 1
    if current % Int(_PAYLOAD_ALIGNMENT) != 0 or payload_size > UInt64(
        len(bytes) - current
    ):
        raise TensorPackError.invalid_format
    var payload_end = current + Int(payload_size)
    var payload = List[UInt8](bytes[current:payload_end])
    current = payload_end
    if _payload_crc32(payload) != crc:
        raise TensorPackError.invalid_format
    return payload^


def _read_record(
    bytes: List[UInt8],
    offset: Int,
    previous_name: String,
    has_previous: Bool,
    declared_count: UInt64,
    total_payload_bytes: UInt64,
    budget: ResourceBudget,
) raises TensorPackError -> _DecodedRecord:
    var header = _read_record_header(bytes, offset)
    var decoded_shape = _read_shape(bytes, header.next_offset, header.rank)
    if decoded_shape.element_count != header.element_count:
        raise TensorPackError.invalid_format
    var data_type: ElementDataType
    try:
        data_type = _parse_element_data_type(header.data_type_code)
    except _:
        raise TensorPackError.invalid_format
    var width = UInt64(data_type.byte_count())
    if (
        decoded_shape.element_count > UInt64.MAX // width
        or decoded_shape.element_count * width != header.payload_size
    ):
        raise TensorPackError.invalid_format
    var admitted_payload_bytes = _checked_add_typed(
        total_payload_bytes, header.payload_size
    )
    _require_budget_typed(
        UInt64(len(bytes)), declared_count, admitted_payload_bytes, budget
    )

    var current = decoded_shape.next_offset
    if header.name_size > UInt64(len(bytes) - current):
        raise TensorPackError.invalid_format
    var name_end = current + Int(header.name_size)
    var name: String
    try:
        name = String(from_utf8=bytes[current:name_end])
    except _:
        raise TensorPackError.invalid_format
    current = name_end
    if has_previous and not _name_less(previous_name, name):
        raise TensorPackError.invalid_format

    var payload = _read_record_payload(
        bytes, current, header.payload_size, header.crc
    )
    var record: TensorRecord
    try:
        record = TensorRecord(name, data_type, decoded_shape.shape, payload)
    except _:
        raise TensorPackError.invalid_format
    return _DecodedRecord(record^, current, admitted_payload_bytes)


def _decode_tensor_pack(
    bytes: List[UInt8], budget: ResourceBudget
) raises TensorPackError -> TensorPack:
    var declared_count = _read_file_header(bytes, budget)
    var offset = _FILE_HEADER_BYTES
    var records = List[TensorRecord](capacity=Int(declared_count))
    var previous_name = String()
    var has_previous = False
    var total_payload_bytes = UInt64(0)
    for _ in range(Int(declared_count)):
        var decoded = _read_record(
            bytes,
            offset,
            previous_name,
            has_previous,
            declared_count,
            total_payload_bytes,
            budget,
        )
        offset = decoded.next_offset
        total_payload_bytes = decoded.total_payload_bytes
        previous_name = decoded.record.name()
        has_previous = True
        var record_copy: TensorRecord
        try:
            record_copy = decoded.record.copy()
            records.append(record_copy^)
        except _:
            raise TensorPackError.decoded_buffer_allocation_failed
    if offset != len(bytes):
        raise TensorPackError.invalid_format
    try:
        return TensorPack(records^)
    except _:
        raise TensorPackError.invalid_format
