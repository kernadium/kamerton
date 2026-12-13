"""Immutable validated TensorPack values bridging Triton dtypes to canonical TensorPack."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import pairwise

from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecordExtent,
)
from kamerton_canonical.tensorpack import (
    TensorRecord as CanonicalTensorRecord,
)

from kamerton_triton.data_type import ElementDataType

from .errors import TensorPackErrorCode, TensorPackFormatError

_MAXIMUM_UNSIGNED_32 = (1 << 32) - 1
_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1
_MAXIMUM_NAME_BYTES = 512
_MAXIMUM_RANK = 8
_CANONICAL_NAME = re.compile(rb"[a-z][a-z0-9_]*(?:\.(?:[a-z][a-z0-9_]*|[0-9]+))*\Z")

_ELEMENT_TO_CANONICAL: dict[ElementDataType, TensorDType] = {
    ElementDataType.FP32: TensorDType.FP32,
    ElementDataType.FP64: TensorDType.FP64,
    ElementDataType.FP16: TensorDType.FP16,
    ElementDataType.BF16: TensorDType.BF16,
    ElementDataType.UINT8: TensorDType.UINT8,
    ElementDataType.INT8: TensorDType.INT8,
    ElementDataType.UINT32: TensorDType.UINT32,
    ElementDataType.UINT64: TensorDType.UINT64,
}
_CANONICAL_TO_ELEMENT: dict[TensorDType, ElementDataType] = {
    canonical: element for element, canonical in _ELEMENT_TO_CANONICAL.items()
}


def _require_unsigned(value: int, maximum: int, role: str) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise TensorPackFormatError(f"{role} is outside its unsigned range")
    return value


def _checked_element_count(shape: tuple[int, ...]) -> int:
    if len(shape) > _MAXIMUM_RANK:
        raise TensorPackFormatError("tensor rank must be in [0, 8]")
    count = 1
    for dimension in shape:
        _require_unsigned(dimension, _MAXIMUM_UNSIGNED_64, "tensor dimension")
        if dimension == 0:
            raise TensorPackFormatError("non-scalar tensor dimensions must be positive")
        if count > _MAXIMUM_UNSIGNED_64 // dimension:
            raise TensorPackFormatError("tensor element count overflows unsigned-64")
        count *= dimension
    return count


@dataclass(frozen=True, slots=True)
class ResourceBudget:
    """Caller-owned implementation ceilings; these values are never serialized."""

    maximum_file_bytes: int
    maximum_tensor_count: int
    maximum_total_payload_bytes: int

    def __post_init__(self) -> None:
        _require_unsigned(self.maximum_file_bytes, _MAXIMUM_UNSIGNED_64, "maximum_file_bytes")
        _require_unsigned(
            self.maximum_tensor_count,
            _MAXIMUM_UNSIGNED_32,
            "maximum_tensor_count",
        )
        _require_unsigned(
            self.maximum_total_payload_bytes,
            _MAXIMUM_UNSIGNED_64,
            "maximum_total_payload_bytes",
        )


@dataclass(frozen=True, slots=True)
class TensorRecord:
    """One canonical tensor record with immutable payload storage."""

    name: str
    element_data_type: ElementDataType
    shape: tuple[int, ...]
    payload: bytes
    element_count: int = field(init=False)

    def __post_init__(self) -> None:
        if type(self.name) is not str:
            raise TensorPackFormatError("tensor name must be a string")
        try:
            encoded_name = self.name.encode("ascii")
        except UnicodeEncodeError as error:
            raise TensorPackFormatError("tensor name is not canonical ASCII") from error
        if (
            not 1 <= len(encoded_name) <= _MAXIMUM_NAME_BYTES
            or _CANONICAL_NAME.fullmatch(encoded_name) is None
        ):
            raise TensorPackFormatError("tensor name is not canonical")
        if type(self.element_data_type) is not ElementDataType:
            raise TensorPackFormatError("tensor element data type is not admitted")
        if type(self.shape) is not tuple:
            raise TensorPackFormatError("tensor shape must be an immutable tuple")
        if type(self.payload) is not bytes:
            raise TensorPackFormatError("tensor payload must be immutable bytes")
        count = _checked_element_count(self.shape)
        if count > _MAXIMUM_UNSIGNED_64 // self.element_data_type.byte_count:
            raise TensorPackFormatError("tensor payload byte count overflows unsigned-64")
        if count * self.element_data_type.byte_count != len(self.payload):
            raise TensorPackFormatError("tensor payload size does not match dtype and shape")
        object.__setattr__(self, "element_count", count)


@dataclass(frozen=True, slots=True)
class TensorPack:
    """Authenticated records in canonical unsigned-byte name order."""

    records: tuple[TensorRecord, ...]

    def __post_init__(self) -> None:
        if type(self.records) is not tuple:
            raise TensorPackFormatError("TensorPack records must be an immutable tuple")
        if any(type(record) is not TensorRecord for record in self.records):
            raise TensorPackFormatError("TensorPack records must contain only tensor records")
        names = tuple(record.name.encode("ascii") for record in self.records)
        if any(left >= right for left, right in pairwise(names)):
            raise TensorPackFormatError("TensorPack records must have unique canonical order")

    def find(self, name: str) -> TensorRecord:
        for record in self.records:
            if record.name == name:
                return record
        raise TensorPackFormatError(
            "TensorPack does not contain the requested tensor",
            TensorPackErrorCode.REQUESTED_TENSOR_MISSING,
        )


def _to_canonical_budget(value: ResourceBudget) -> TensorPackResourceBudget:
    if type(value) is not ResourceBudget:
        raise TensorPackFormatError("TensorPack operation requires a canonical ResourceBudget")
    snapshot = ResourceBudget(
        value.maximum_file_bytes,
        value.maximum_tensor_count,
        value.maximum_total_payload_bytes,
    )
    return TensorPackResourceBudget(
        maximum_file_byte_count=snapshot.maximum_file_bytes,
        maximum_tensor_count=snapshot.maximum_tensor_count,
        maximum_total_payload_byte_count=snapshot.maximum_total_payload_bytes,
    )


def _to_canonical_record(record: TensorRecord) -> CanonicalTensorRecord:
    return CanonicalTensorRecord(
        name=record.name,
        dtype=_ELEMENT_TO_CANONICAL[record.element_data_type],
        shape=record.shape,
        payload=record.payload,
    )


def _from_canonical_record(record: CanonicalTensorRecord) -> TensorRecord:
    return TensorRecord(
        name=record.name,
        element_data_type=_CANONICAL_TO_ELEMENT[record.dtype],
        shape=record.shape,
        payload=record.payload,
    )


__all__ = [
    "ResourceBudget",
    "TensorPack",
    "TensorRecord",
    "TensorRecordExtent",
    "_from_canonical_record",
    "_to_canonical_budget",
    "_to_canonical_record",
]
