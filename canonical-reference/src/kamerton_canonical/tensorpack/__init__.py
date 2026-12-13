"""Canonical aligned TensorPack v1 facade from TENSORPACK-001."""

import hashlib
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from io import BytesIO
from math import prod
from typing import BinaryIO

from ..errors import ArtifactTransactionError
from .codec import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    TensorPackStagedRecordSink,
    TensorPackStagedSink,
    decode_tensorpack,
    encode_tensorpack,
    hash_tensorpack_stream,
    read_tensorpack_record,
    read_tensorpack_record_from_stream,
    read_tensorpack_stream,
    read_tensorpack_to_staged_sink,
    stage_tensorpack_stream,
    tensorpack_sha256,
    write_tensorpack_stream,
)
from .errors import TensorPackFormatError
from .records import (
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
)

__all__ = [
    "WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT",
    "PrivateArtifactCapture",
    "TensorDType",
    "TensorPackFormatError",
    "TensorPackResourceBudget",
    "TensorPackStagedRecordSink",
    "TensorPackStagedSink",
    "TensorPackWriteReceipt",
    "TensorRecord",
    "TensorRecordExtent",
    "TensorRecordSource",
    "decode_tensorpack",
    "encode_tensor_records",
    "encode_tensorpack",
    "hash_tensorpack_stream",
    "read_tensorpack_record",
    "read_tensorpack_record_from_stream",
    "read_tensorpack_stream",
    "read_tensorpack_to_staged_sink",
    "stage_tensorpack_stream",
    "tensorpack_extent",
    "tensorpack_inventory",
    "tensorpack_sha256",
    "write_tensorpack_stream",
]


class _CaptureStage(BytesIO):
    def __init__(self, capture: list[bytes]) -> None:
        super().__init__()
        self._capture = capture

    def close(self) -> None:
        if not self.closed:
            self._capture[:] = (self.getvalue(),)
        super().close()


class PrivateArtifactCapture:
    """One private staged TensorPack byte image, verified before engine publication."""

    def __init__(self) -> None:
        self._captured: list[bytes] = []
        self._payload: bytes | None = None

    def open_staging(self) -> BinaryIO:
        if self._captured or self._payload is not None:
            raise ValueError("private capture stage already exists")
        return _CaptureStage(self._captured)

    def open_staged_source(self) -> BinaryIO:
        return BytesIO(self._captured[0])

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        if self._payload is not None:
            raise ValueError("private capture already published")
        payload = self._captured[0]
        if (
            receipt.file_byte_count != len(payload)
            or receipt.sha256 != hashlib.sha256(payload).hexdigest()
        ):
            raise ValueError("private capture differs from its authenticated receipt")
        self._payload = payload
        self._captured.clear()

    def abort(self) -> None:
        self._captured.clear()
        self._payload = None

    @property
    def payload(self) -> bytes:
        """Return only a complete privately authenticated image."""
        if self._payload is None:
            raise ValueError("private capture has not published a complete image")
        return self._payload


@dataclass(frozen=True, slots=True)
class TensorRecordExtent:
    """Representation-only physical metadata exposed after complete codec authentication."""

    name: str
    dtype_code: int
    shape: tuple[int, ...]
    payload_offset_bytes: int
    payload_byte_count: int


class _DiscardPayload(BytesIO):
    def write(self, value: object) -> int:
        if not isinstance(value, (bytes, bytearray, memoryview)):
            raise TypeError("authenticated payload chunk must expose byte storage")
        return memoryview(value).nbytes


class _InventoryCapture:
    def __init__(self, source: BytesIO) -> None:
        self.source = source
        self.candidates: list[TensorRecordExtent] = []
        self.committed: tuple[TensorRecordExtent, ...] | None = None

    def open_record(
        self, *, name: str, dtype: TensorDType, shape: tuple[int, ...], payload_byte_count: int
    ) -> BinaryIO:
        self.candidates.append(
            TensorRecordExtent(name, dtype.code, shape, self.source.tell(), payload_byte_count)
        )
        return _DiscardPayload()

    def commit(self) -> None:
        self.committed = tuple(self.candidates)

    def abort(self) -> None:
        self.candidates.clear()
        self.committed = None


def tensorpack_inventory(
    payload: bytes, sha256: str, resource_budget: TensorPackResourceBudget
) -> tuple[TensorRecordExtent, ...]:
    """Retain Triton's extent projection through the designated codec's full SHA/CRC/EOF read."""
    source = BytesIO(payload)
    capture = _InventoryCapture(source)
    read_tensorpack_to_staged_sink(
        source,
        capture,
        expected_file_byte_count=len(payload),
        expected_sha256=sha256,
        resource_budget=resource_budget,
    )
    if capture.committed is None:
        raise ArtifactTransactionError("TensorPack inventory was not authenticated")
    return capture.committed


def encode_tensor_records(
    records: Iterable[TensorRecord], resource_budget: TensorPackResourceBudget
) -> bytes:
    """Capture immutable records with the already designated bounded TensorPack writer."""
    capture = PrivateArtifactCapture()
    sources = tuple(
        TensorRecordSource(
            name=item.name,
            dtype=item.dtype,
            shape=item.shape,
            payload_byte_count=len(item.payload),
            open_payload=partial(BytesIO, item.payload),
        )
        for item in records
    )
    write_tensorpack_stream(capture, sources, resource_budget=resource_budget)
    return capture.payload


# Contract: TENSORPACK-001 v1 fixed wire headers, dimensions and payload alignment.
_FILE_HEADER_BYTES = struct.calcsize("<16sHHIII")
_RECORD_HEADER_BYTES = struct.calcsize("<HBBIQQII")
_DIMENSION_BYTES = 8
_ALIGNMENT = 64
_MAXIMUM_U32 = (1 << 32) - 1
_MAXIMUM_U64 = (1 << 64) - 1


def tensorpack_extent(layout: Iterable[tuple[str, int, tuple[int, ...]]]) -> tuple[int, int, int]:
    """Return exact encoded bytes, record count and payload bytes from a local layout."""
    offset, count, total_payload = _FILE_HEADER_BYTES, 0, 0
    for name, width, shape in sorted(layout, key=lambda row: row[0].encode("utf-8")):
        payload_bytes = prod(shape) * width
        offset += _RECORD_HEADER_BYTES + len(shape) * _DIMENSION_BYTES + len(name.encode("utf-8"))
        offset += (-offset) % _ALIGNMENT + payload_bytes
        total_payload += payload_bytes
        count += 1
    if count > _MAXIMUM_U32 or offset > _MAXIMUM_U64 or total_payload > _MAXIMUM_U64:
        raise ValueError("optimizer state TensorPack extent exceeds its unsigned wire fields")
    return offset, count, total_payload
