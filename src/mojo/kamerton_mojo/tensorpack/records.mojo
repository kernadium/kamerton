"""Validated in-memory values used by the TensorPack v1 facade."""

from std.collections import List

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.tensorpack.errors import TensorPackError


@fieldwise_init
struct ResourceBudget(ImplicitlyCopyable):
    """Caller-owned resource ceilings; no value is serialized."""

    var maximum_file_bytes: UInt64
    var maximum_tensor_count: UInt32
    var maximum_total_payload_bytes: UInt64


def _is_ascii_letter(value: UInt8) -> Bool:
    return value >= 97 and value <= 122


def _is_ascii_digit(value: UInt8) -> Bool:
    return value >= 48 and value <= 57


def _is_identifier_tail(value: UInt8) -> Bool:
    return _is_ascii_letter(value) or _is_ascii_digit(value) or value == 95


def _valid_identifier_segment(
    name: String, segment_start: Int, segment_end: Int
) -> Bool:
    var bytes = name.as_bytes()
    if not _is_ascii_letter(bytes[segment_start]):
        return False
    for index in range(segment_start + 1, segment_end):
        if not _is_identifier_tail(bytes[index]):
            return False
    return True


def _valid_numeric_segment(
    name: String, segment_start: Int, segment_end: Int
) -> Bool:
    var bytes = name.as_bytes()
    for index in range(segment_start, segment_end):
        if not _is_ascii_digit(bytes[index]):
            return False
    return True


def _valid_name_segment(
    name: String, segment_start: Int, segment_end: Int, first_segment: Bool
) -> Bool:
    if _valid_identifier_segment(name, segment_start, segment_end):
        return True
    if first_segment:
        return False
    return _valid_numeric_segment(name, segment_start, segment_end)


def _valid_name(name: String) -> Bool:
    var bytes = name.as_bytes()
    if len(bytes) == 0 or len(bytes) > 512:
        return False
    var segment_start = 0
    var first_segment = True
    while segment_start < len(bytes):
        var segment_end = segment_start
        while segment_end < len(bytes) and bytes[segment_end] != 46:
            segment_end += 1
        if segment_end == segment_start or not _valid_name_segment(
            name, segment_start, segment_end, first_segment
        ):
            return False
        if segment_end == len(bytes):
            return True
        segment_start = segment_end + 1
        first_segment = False
    return False


def _name_less(left: String, right: String) -> Bool:
    var left_bytes = left.as_bytes()
    var right_bytes = right.as_bytes()
    var common = len(left_bytes) if len(left_bytes) < len(right_bytes) else len(
        right_bytes
    )
    for index in range(common):
        if left_bytes[index] < right_bytes[index]:
            return True
        if left_bytes[index] > right_bytes[index]:
            return False
    return len(left_bytes) < len(right_bytes)


struct TensorRecord(Movable):
    """Validated tensor metadata and defensively owned payload bytes."""

    var _name: String
    var _data_type: ElementDataType
    var _shape: List[UInt64]
    var _element_count: UInt64
    var _payload: List[UInt8]

    def __init__(
        out self,
        name: String,
        data_type: ElementDataType,
        shape: List[UInt64],
        payload: List[UInt8],
    ) raises TensorPackError:
        if not _valid_name(name):
            raise TensorPackError.invalid_tensor_record
        if len(shape) > 8:
            raise TensorPackError.invalid_tensor_record
        var element_count = UInt64(1)
        for dimension in shape:
            if dimension == 0:
                raise TensorPackError.invalid_tensor_record
            if element_count > UInt64.MAX // dimension:
                raise TensorPackError.invalid_tensor_record
            element_count *= dimension
        var width = UInt64(data_type.byte_count())
        if element_count > UInt64.MAX // width:
            raise TensorPackError.invalid_tensor_record
        if element_count * width != UInt64(len(payload)):
            raise TensorPackError.invalid_tensor_record
        self._name = name
        self._data_type = data_type
        self._shape = shape.copy()
        self._element_count = element_count
        self._payload = payload.copy()

    def copy(self) raises TensorPackError -> Self:
        return Self(self._name, self._data_type, self._shape, self._payload)

    def name(self) -> String:
        return self._name

    def element_data_type(self) -> ElementDataType:
        return self._data_type

    def shape(self) -> List[UInt64]:
        return self._shape.copy()

    def element_count(self) -> UInt64:
        return self._element_count

    def payload(self) -> List[UInt8]:
        return self._payload.copy()


struct TensorPack(Movable):
    """Authenticated records in canonical unsigned-byte name order."""

    var _records: List[TensorRecord]

    def __init__(
        out self, var records: List[TensorRecord]
    ) raises TensorPackError:
        for index in range(1, len(records)):
            if not _name_less(records[index - 1].name(), records[index].name()):
                raise TensorPackError.invalid_tensor_pack_order
        self._records = records^

    def records(self) raises TensorPackError -> List[TensorRecord]:
        var result = List[TensorRecord](capacity=len(self._records))
        for index in range(len(self._records)):
            result.append(self._records[index].copy())
        return result^

    def find(self, name: String) raises TensorPackError -> TensorRecord:
        for index in range(len(self._records)):
            if self._records[index].name() == name:
                return self._records[index].copy()
        raise TensorPackError.tensor_not_found
