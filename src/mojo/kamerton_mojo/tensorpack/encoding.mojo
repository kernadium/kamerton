"""Source-private canonical TensorPack v1 encoding."""

from std.collections import List

from kamerton_mojo.tensorpack.element_data_type import (
    _element_data_type_code,
)
from kamerton_mojo.tensorpack.errors import TensorPackError
from kamerton_mojo.tensorpack.records import (
    _name_less,
    ResourceBudget,
    TensorRecord,
)
from kamerton_mojo.tensorpack.wire import (
    _checked_add,
    _padding_for,
    _payload_crc32,
    _require_budget,
    _write_unsigned,
    _FILE_HEADER_BYTES,
    _MAGIC,
    _PAYLOAD_ALIGNMENT,
    _RECORD_HEADER_BYTES,
)


def _canonical_order(
    records: List[TensorRecord],
) raises TensorPackError -> List[Int]:
    var order = List[Int](capacity=len(records))
    for index in range(len(records)):
        order.append(index)
    for index in range(1, len(order)):
        var selected = order[index]
        var position = index
        while position > 0 and _name_less(
            records[selected].name(), records[order[position - 1]].name()
        ):
            order[position] = order[position - 1]
            position -= 1
        order[position] = selected
    for index in range(1, len(order)):
        if records[order[index - 1]].name() == records[order[index]].name():
            raise TensorPackError.invalid_encode_request
    return order^


@fieldwise_init
struct _EncodingPlan(Movable):
    var order: List[Int]
    var paddings: List[UInt64]
    var file_bytes: UInt64


def _plan_encoding(
    records: List[TensorRecord], budget: ResourceBudget
) raises TensorPackError -> _EncodingPlan:
    var order = _canonical_order(records)
    var file_bytes = UInt64(_FILE_HEADER_BYTES)
    var total_payload_bytes = UInt64(0)
    var paddings = List[UInt64](capacity=len(records))
    for position in range(len(order)):
        var record = records[order[position]].copy()
        var shape = record.shape()
        var payload = record.payload()
        file_bytes = _checked_add(file_bytes, UInt64(_RECORD_HEADER_BYTES))
        file_bytes = _checked_add(file_bytes, UInt64(len(shape)) * UInt64(8))
        file_bytes = _checked_add(
            file_bytes, UInt64(len(record.name().as_bytes()))
        )
        var padding = _padding_for(file_bytes)
        paddings.append(padding)
        file_bytes = _checked_add(file_bytes, padding)
        file_bytes = _checked_add(file_bytes, UInt64(len(payload)))
        total_payload_bytes = _checked_add(
            total_payload_bytes, UInt64(len(payload))
        )
    _require_budget(
        file_bytes, UInt64(len(records)), total_payload_bytes, budget
    )
    if file_bytes > UInt64(Int.MAX):
        raise TensorPackError.encoded_buffer_allocation_failed
    return _EncodingPlan(order^, paddings^, file_bytes)


def _new_output(
    file_bytes: UInt64, tensor_count: Int
) raises TensorPackError -> List[UInt8]:
    var output = List[UInt8](length=Int(file_bytes), fill=0)
    var magic = String(_MAGIC).as_bytes()
    for index in range(16):
        output[index] = magic[index]
    _write_unsigned(output, 16, 1, 2)
    _write_unsigned(output, 18, 0, 2)
    _write_unsigned(output, 20, UInt64(tensor_count), 4)
    _write_unsigned(output, 24, _PAYLOAD_ALIGNMENT, 4)
    _write_unsigned(output, 28, 0, 4)
    return output^


def _write_record(
    mut output: List[UInt8], offset: Int, record: TensorRecord, padding: UInt64
) raises TensorPackError -> Int:
    var current = offset
    var name = record.name().as_bytes()
    var shape = record.shape()
    var payload = record.payload()
    _write_unsigned(output, current, UInt64(len(name)), 2)
    _write_unsigned(
        output,
        current + 2,
        UInt64(_element_data_type_code(record.element_data_type())),
        1,
    )
    _write_unsigned(output, current + 3, UInt64(len(shape)), 1)
    _write_unsigned(output, current + 4, 0, 4)
    _write_unsigned(output, current + 8, record.element_count(), 8)
    _write_unsigned(output, current + 16, UInt64(len(payload)), 8)
    _write_unsigned(output, current + 24, UInt64(_payload_crc32(payload)), 4)
    _write_unsigned(output, current + 28, 0, 4)
    current += _RECORD_HEADER_BYTES
    for dimension in shape:
        _write_unsigned(output, current, dimension, 8)
        current += 8
    for value in name:
        output[current] = value
        current += 1
    current += Int(padding)
    for value in payload:
        output[current] = value
        current += 1
    return current


def _encode_tensor_pack(
    records: List[TensorRecord], budget: ResourceBudget
) raises TensorPackError -> List[UInt8]:
    if UInt64(len(records)) > UInt64(UInt32.MAX):
        raise TensorPackError.invalid_encode_request
    var plan = _plan_encoding(records, budget)
    var output = _new_output(plan.file_bytes, len(records))
    var offset = _FILE_HEADER_BYTES
    for position in range(len(plan.order)):
        var record = records[plan.order[position]].copy()
        offset = _write_record(output, offset, record, plan.paddings[position])
    if offset != len(output):
        raise TensorPackError.invalid_encode_request
    return output^


@fieldwise_init
struct _TensorPackPayloadLayout(Movable):
    """Existing canonical encoding and its raw payload/CRC locations.

    Construct once for resident identity evaluation. Updating resident payload
    bytes and CRCs preserves exactly the existing writer's canonical encoding.
    """

    var template: List[UInt8]
    var payload_offsets: List[Int]
    var crc_offsets: List[Int]


def _tensor_pack_payload_layout(
    records: List[TensorRecord], budget: ResourceBudget
) raises TensorPackError -> _TensorPackPayloadLayout:
    var plan = _plan_encoding(records, budget)
    var output = _new_output(plan.file_bytes, len(records))
    var payload_offsets = List[Int](length=len(records), fill=0)
    var crc_offsets = List[Int](length=len(records), fill=0)
    var offset = _FILE_HEADER_BYTES
    for position in range(len(plan.order)):
        var index = plan.order[position]
        var record = records[index].copy()
        crc_offsets[index] = offset + 24
        offset = _write_record(output, offset, record, plan.paddings[position])
        payload_offsets[index] = offset - len(record.payload())
    if offset != len(output):
        raise TensorPackError.invalid_encode_request
    return _TensorPackPayloadLayout(output^, payload_offsets^, crc_offsets^)
