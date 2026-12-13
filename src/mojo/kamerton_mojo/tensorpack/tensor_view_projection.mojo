"""Exact logical storage-word projection shared by native artifact owners."""

from std.collections import List

from kamerton_mojo.data_type import TensorView
from kamerton_mojo.data_type.tensor_extent import TensorExtent
from kamerton_mojo.tensorpack.errors import TensorPackError
from kamerton_mojo.tensorpack.records import TensorRecord


def _record_from_view(
    name: String, view: TensorView
) raises TensorPackError -> TensorRecord:
    var data_type = view.element_data_type()
    var dimensions = view.shape_dimensions()
    var element_count = UInt64(1)
    for dimension in dimensions:
        if dimension != 0 and element_count > UInt64.MAX // dimension:
            raise TensorPackError.invalid_tensor_record
        element_count *= dimension
    var width = UInt64(data_type.byte_count())
    if element_count > UInt64(Int.MAX) // width:
        raise TensorPackError.invalid_tensor_record
    var payload = List[UInt8](capacity=Int(element_count * width))
    for index in range(Int(element_count)):
        var bits: UInt64
        try:
            bits = view.logical_bits(UInt64(index))
        except _:
            raise TensorPackError.invalid_tensor_record
        for byte_index in range(Int(width)):
            payload.append(
                UInt8((bits >> UInt64(byte_index * 8)) & UInt64(255))
            )
    return TensorRecord(name, data_type, dimensions, payload)


def _view_from_record(
    record: TensorRecord,
) raises TensorPackError -> TensorView:
    var width = Int(record.element_data_type().byte_count())
    var payload = record.payload()
    var storage = List[UInt64](capacity=Int(record.element_count()))
    for index in range(Int(record.element_count())):
        var bits = UInt64(0)
        for byte_index in range(width):
            bits |= UInt64(payload[index * width + byte_index]) << UInt64(
                byte_index * 8
            )
        storage.append(bits)
    var shape: TensorExtent
    try:
        shape = TensorExtent(record.shape())
    except _:
        raise TensorPackError.invalid_tensor_record
    try:
        return TensorView.contiguous(
            storage^, shape.dimensions(), record.element_data_type()
        )
    except _:
        raise TensorPackError.invalid_tensor_record
