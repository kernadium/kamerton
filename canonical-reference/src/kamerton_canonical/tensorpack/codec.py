"""Canonical TensorPack v1 bounded streaming and authenticated publication."""

import binascii
import hashlib
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from typing import BinaryIO, Final

from ..errors import CanonicalReferenceError
from ._bounded_io import (
    TensorPackStagedRecordSink,
    TensorPackStagedSink,
    _abort_preserving_primary,
    _closing_preserving_primary,
    _Output,
    _Reader,
    _RecordSourceSnapshot,
    _snapshot_budget,
    _snapshot_record_source,
    _source_chunks,
)
from .errors import TensorPackFormatError
from .records import (
    MAXIMUM_NAME_BYTE_COUNT,
    MAXIMUM_RANK,
    MAXIMUM_U32,
    MAXIMUM_U64,
    NAME_PATTERN,
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
    _checked_u64_add,
    canonical_name_bytes,
    checked_element_count,
)

_MAGIC: Final = b"kamerton_tpk\x00\x00\x00\x00"
_ALIGNMENT: Final = 64
_FILE_HEADER: Final = struct.Struct("<16sHHIII")
_RECORD_HEADER: Final = struct.Struct("<HBBIQQII")
WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT: Final = 1 << 24
_TINY_BUDGET: Final = TensorPackResourceBudget(
    maximum_file_byte_count=WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    maximum_tensor_count=MAXIMUM_U32,
    maximum_total_payload_byte_count=WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
)


def _digest(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise CanonicalReferenceError("expected SHA-256 must be lowercase 64-hex")
    return value


@dataclass(frozen=True, slots=True)
class _Metadata:
    name: str
    dtype: TensorDType
    shape: tuple[int, ...]
    payload_bytes: int
    crc32: int


def _metadata(reader: _Reader, previous_name: bytes | None) -> tuple[_Metadata, bytes]:
    fields = _RECORD_HEADER.unpack(reader.exact(_RECORD_HEADER.size, "tensor record header"))
    name_bytes_count, dtype_code, rank, flags = fields[:4]
    element_count, payload_bytes, crc32, reserved = fields[4:]
    if not 1 <= name_bytes_count <= MAXIMUM_NAME_BYTE_COUNT or rank > MAXIMUM_RANK:
        raise TensorPackFormatError("invalid name count or rank")
    if flags != 0 or reserved != 0:
        raise TensorPackFormatError("unknown record flags or reserved bits")
    dtype = next((value for value in TensorDType if value.code == dtype_code), None)
    if dtype is None:
        raise TensorPackFormatError("unknown dtype code")
    shape_bytes = reader.exact(rank * 8, "shape dimensions")
    shape = tuple(value[0] for value in struct.iter_unpack("<Q", shape_bytes))
    observed_count = checked_element_count(shape, TensorPackFormatError)
    if (
        observed_count != element_count
        or observed_count > MAXIMUM_U64 // dtype.byte_count
        or observed_count * dtype.byte_count != payload_bytes
    ):
        raise TensorPackFormatError("element or payload byte count does not match shape/dtype")
    name_bytes = reader.exact(name_bytes_count, "tensor name")
    try:
        name = name_bytes.decode("utf-8", errors="strict")
    except UnicodeDecodeError as error:
        raise TensorPackFormatError("tensor name is not strict UTF-8") from error
    if NAME_PATTERN.fullmatch(name) is None or (
        previous_name is not None and name_bytes <= previous_name
    ):
        raise TensorPackFormatError("tensor name grammar or ascending order is invalid")
    if any(reader.exact(-reader.offset % _ALIGNMENT, "payload padding")):
        raise TensorPackFormatError("payload padding is nonzero")
    return _Metadata(name, dtype, shape, payload_bytes, crc32), name_bytes


def _read(
    source: BinaryIO,
    size: int,
    expected_sha256: str,
    budget: TensorPackResourceBudget,
    target: tuple[frozenset[str] | None, TensorPackStagedRecordSink | None],
) -> tuple[TensorRecord, ...]:
    selected_names, staged_sink = target
    reader = _Reader(source, size, budget)
    header = _FILE_HEADER.unpack(reader.exact(_FILE_HEADER.size, "file header"))
    magic, major, minor, tensor_count, alignment, flags = header
    if (magic, major, minor, alignment, flags) != (_MAGIC, 1, 0, _ALIGNMENT, 0):
        raise TensorPackFormatError("noncanonical TensorPack magic, version, alignment, or flags")
    if tensor_count > budget.maximum_tensor_count:
        raise TensorPackFormatError("tensor count exceeds the resource budget")
    retained: list[tuple[_Metadata, bytearray]] = []
    previous_name: bytes | None = None
    for _tensor_number in range(tensor_count):
        record, previous_name = _metadata(reader, previous_name)
        retain = selected_names is None or record.name in selected_names
        open_destination = (
            partial(
                staged_sink.open_record,
                name=record.name,
                dtype=record.dtype,
                shape=record.shape,
                payload_byte_count=record.payload_bytes,
            )
            if staged_sink is not None
            else None
        )
        payload = reader.payload(record.payload_bytes, record.crc32, retain, open_destination)
        if payload is not None:
            retained.append((record, payload))
    reader.finish(expected_sha256)
    return tuple(
        TensorRecord(name=row.name, dtype=row.dtype, shape=row.shape, payload=bytes(payload))
        for row, payload in retained
    )


@dataclass(frozen=True, slots=True)
class _Prepared:
    source: _RecordSourceSnapshot
    crc32: int


def _ordered_extent(
    records: Iterable[TensorRecordSource], budget: TensorPackResourceBudget
) -> tuple[tuple[_RecordSourceSnapshot, ...], int]:
    if _FILE_HEADER.size > budget.maximum_file_byte_count:
        raise CanonicalReferenceError("TensorPack exceeds the writer file resource budget")
    minimum_record_extent = _RECORD_HEADER.size + 2
    maximum_records_for_file = (
        budget.maximum_file_byte_count - _FILE_HEADER.size
    ) // minimum_record_extent
    captured: list[_RecordSourceSnapshot] = []
    for record in records:
        if len(captured) >= budget.maximum_tensor_count:
            raise CanonicalReferenceError("tensor count exceeds the writer resource budget")
        if len(captured) >= maximum_records_for_file:
            raise CanonicalReferenceError("TensorPack exceeds the writer file resource budget")
        captured.append(_snapshot_record_source(record))
    ordered = tuple(sorted(captured, key=lambda value: value.name_bytes))
    names = tuple(value.name_bytes for value in ordered)
    if len(set(names)) != len(names):
        raise CanonicalReferenceError("duplicate tensor names are forbidden")
    offset = _FILE_HEADER.size
    payload_total = 0
    for source, name_bytes in zip(ordered, names, strict=True):
        metadata_bytes = _RECORD_HEADER.size + len(source.shape) * 8 + len(name_bytes)
        offset = _checked_u64_add(offset, metadata_bytes, "record extent", CanonicalReferenceError)
        offset = _checked_u64_add(
            offset, -offset % _ALIGNMENT, "padding extent", CanonicalReferenceError
        )
        offset = _checked_u64_add(
            offset, source.payload_byte_count, "payload extent", CanonicalReferenceError
        )
        payload_total = _checked_u64_add(
            payload_total,
            source.payload_byte_count,
            "total payload byte count",
            CanonicalReferenceError,
        )
        if offset > budget.maximum_file_byte_count:
            raise CanonicalReferenceError("TensorPack exceeds the writer file resource budget")
        if payload_total > budget.maximum_total_payload_byte_count:
            raise CanonicalReferenceError("TensorPack exceeds the writer payload resource budget")
    return ordered, offset


def _prepare(ordered: tuple[_RecordSourceSnapshot, ...]) -> tuple[_Prepared, ...]:
    prepared: list[_Prepared] = []
    for source in ordered:
        crc32 = 0
        for chunk in _source_chunks(source):
            crc32 = binascii.crc32(chunk, crc32)
        prepared.append(_Prepared(source, crc32 & MAXIMUM_U32))
    return tuple(prepared)


def _emit(
    sink: BinaryIO, prepared: tuple[_Prepared, ...], expected_size: int
) -> TensorPackWriteReceipt:
    output = _Output(sink)
    output.write(_FILE_HEADER.pack(_MAGIC, 1, 0, len(prepared), _ALIGNMENT, 0))
    for record in prepared:
        source = record.source
        fields = (
            len(source.name_bytes),
            source.dtype.code,
            len(source.shape),
            0,
            checked_element_count(source.shape, CanonicalReferenceError),
            source.payload_byte_count,
            record.crc32,
            0,
        )
        output.write(_RECORD_HEADER.pack(*fields))
        output.write(struct.pack(f"<{len(source.shape)}Q", *source.shape))
        output.write(source.name_bytes)
        output.write(bytes(-output.offset % _ALIGNMENT))
        observed_crc32 = 0
        for chunk in _source_chunks(source):
            observed_crc32 = binascii.crc32(chunk, observed_crc32)
            output.write(chunk)
        if observed_crc32 & MAXIMUM_U32 != record.crc32:
            raise CanonicalReferenceError("reopened payload changed between writer passes")
    if output.offset != expected_size:
        raise CanonicalReferenceError("writer output differs from its checked extent")
    return TensorPackWriteReceipt(file_byte_count=output.offset, sha256=output.sha256.hexdigest())


def hash_tensorpack_stream(
    source: BinaryIO,
    *,
    expected_file_byte_count: int,
    resource_budget: TensorPackResourceBudget,
) -> str:
    """Hash exactly one bounded source without retaining its bytes."""
    reader = _Reader(source, expected_file_byte_count, _snapshot_budget(resource_budget))
    reader.discard(reader.size, "TensorPack file")
    return reader.finish()


def read_tensorpack_stream(
    source: BinaryIO,
    *,
    expected_file_byte_count: int,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> tuple[TensorRecord, ...]:
    """Decode every record from a non-seekable bounded source after complete authentication."""
    return _read(
        source,
        expected_file_byte_count,
        _digest(expected_sha256),
        _snapshot_budget(resource_budget),
        (None, None),
    )


def read_tensorpack_record_from_stream(
    source: BinaryIO,
    tensor_name: str,
    *,
    expected_file_byte_count: int,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> TensorRecord:
    """Retain only one named payload while authenticating every file byte and payload CRC."""
    canonical_name_bytes(tensor_name)
    retained = _read(
        source,
        expected_file_byte_count,
        _digest(expected_sha256),
        _snapshot_budget(resource_budget),
        (frozenset((tensor_name,)), None),
    )
    if not retained:
        raise KeyError(f"tensor name {tensor_name!r} is absent")
    return retained[0]


def read_tensorpack_to_staged_sink(
    source: BinaryIO,
    sink: TensorPackStagedRecordSink,
    *,
    expected_file_byte_count: int,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> None:
    """Stream every payload privately, then commit only after complete authentication."""
    digest = _digest(expected_sha256)
    budget = _snapshot_budget(resource_budget)
    try:
        _read(source, expected_file_byte_count, digest, budget, (frozenset(), sink))
        sink.commit()
    except BaseException:
        _abort_preserving_primary(sink)
        raise


def _verify_emission(
    source: BinaryIO, receipt: TensorPackWriteReceipt, budget: TensorPackResourceBudget
) -> None:
    _read(
        source,
        receipt.file_byte_count,
        receipt.sha256,
        budget,
        (frozenset(), None),
    )


def stage_tensorpack_stream(
    sink: TensorPackStagedSink,
    records: Iterable[TensorRecordSource],
    *,
    resource_budget: TensorPackResourceBudget,
) -> TensorPackWriteReceipt:
    """Emit and fully verify private bytes; the caller must later publish or abort."""
    budget = _snapshot_budget(resource_budget)
    try:
        ordered, expected_size = _ordered_extent(records, budget)
        prepared = _prepare(ordered)
        with _closing_preserving_primary(sink.open_staging()) as staging:
            receipt = _emit(staging, prepared, expected_size)
        with _closing_preserving_primary(sink.open_staged_source()) as staged_source:
            _verify_emission(staged_source, receipt, budget)
    except BaseException:
        _abort_preserving_primary(sink)
        raise
    return receipt


def write_tensorpack_stream(
    sink: TensorPackStagedSink,
    records: Iterable[TensorRecordSource],
    *,
    resource_budget: TensorPackResourceBudget,
) -> TensorPackWriteReceipt:
    """Fully verify private bytes, then create-once publish one canonical TensorPack."""
    receipt = stage_tensorpack_stream(sink, records, resource_budget=resource_budget)
    try:
        sink.publish_create_once(receipt)
    except BaseException:
        _abort_preserving_primary(sink)
        raise
    return receipt


def _record_source(record: TensorRecord) -> TensorRecordSource:
    return TensorRecordSource(
        name=record.name,
        dtype=record.dtype,
        shape=record.shape,
        payload_byte_count=len(record.payload),
        open_payload=partial(BytesIO, record.payload),
    )


def _record_sources(records: Iterable[TensorRecord]) -> Iterable[TensorRecordSource]:
    for record in records:
        if type(record) is not TensorRecord:
            raise CanonicalReferenceError("records must be canonical TensorRecord values")
        yield _record_source(record)


def tensorpack_sha256(tensorpack_bytes: bytes) -> str:
    """Hash immutable bytes through the explicit 16 MiB compatibility adapter."""
    if type(tensorpack_bytes) is not bytes:
        raise TypeError("tensorpack_bytes must be immutable bytes")
    if len(tensorpack_bytes) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        raise CanonicalReferenceError("TensorPack exceeds the whole-bytes adapter limit")
    return hashlib.sha256(tensorpack_bytes).hexdigest()


def encode_tensorpack(records: Iterable[TensorRecord]) -> bytes:
    """Encode and reread small records through the explicit 16 MiB compatibility adapter."""
    ordered, expected_size = _ordered_extent(_record_sources(records), _TINY_BUDGET)
    sink = BytesIO()
    receipt = _emit(sink, _prepare(ordered), expected_size)
    payload = sink.getvalue()
    _verify_emission(BytesIO(payload), receipt, _TINY_BUDGET)
    return payload


def decode_tensorpack(
    tensorpack_bytes: bytes,
    *,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> tuple[TensorRecord, ...]:
    """Decode bytes through the explicit 16 MiB compatibility adapter."""
    if type(tensorpack_bytes) is not bytes:
        raise CanonicalReferenceError("whole-bytes reader needs immutable bytes")
    if len(tensorpack_bytes) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        raise CanonicalReferenceError("TensorPack exceeds the whole-bytes adapter limit")
    return read_tensorpack_stream(
        BytesIO(tensorpack_bytes),
        expected_file_byte_count=len(tensorpack_bytes),
        expected_sha256=expected_sha256,
        resource_budget=resource_budget,
    )


def read_tensorpack_record(
    tensorpack_bytes: bytes,
    tensor_name: str,
    *,
    expected_sha256: str,
    resource_budget: TensorPackResourceBudget,
) -> TensorRecord:
    """Read one record through the explicit 16 MiB compatibility adapter."""
    if type(tensorpack_bytes) is not bytes:
        raise CanonicalReferenceError("whole-bytes reader needs immutable bytes")
    if len(tensorpack_bytes) > WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT:
        raise CanonicalReferenceError("TensorPack exceeds the whole-bytes adapter limit")
    return read_tensorpack_record_from_stream(
        BytesIO(tensorpack_bytes),
        tensor_name,
        expected_file_byte_count=len(tensorpack_bytes),
        expected_sha256=expected_sha256,
        resource_budget=resource_budget,
    )


__all__ = [
    "WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT",
    "TensorPackStagedRecordSink",
    "TensorPackStagedSink",
    "decode_tensorpack",
    "encode_tensorpack",
    "hash_tensorpack_stream",
    "read_tensorpack_record",
    "read_tensorpack_record_from_stream",
    "read_tensorpack_stream",
    "read_tensorpack_to_staged_sink",
    "stage_tensorpack_stream",
    "tensorpack_sha256",
    "write_tensorpack_stream",
]
