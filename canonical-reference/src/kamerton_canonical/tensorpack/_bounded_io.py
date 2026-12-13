"""Private fixed-memory I/O primitives for canonical TensorPack streams."""

import binascii
import hashlib
import hmac
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from typing import BinaryIO, Final, Protocol

from ..errors import CanonicalReferenceError
from .errors import TensorPackFormatError
from .records import (
    MAXIMUM_U32,
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecordSource,
    _checked_u64_add,
    _require_u64,
    _validate_record_metadata,
    canonical_name_bytes,
)

_CHUNK_BYTES: Final = 1 << 16


class TensorPackStagedRecordSink(Protocol):
    """Caller-owned private record staging committed only after full authentication."""

    def open_record(
        self,
        *,
        name: str,
        dtype: TensorDType,
        shape: tuple[int, ...],
        payload_byte_count: int,
    ) -> BinaryIO:
        """Open private storage for one exact-length payload; the reader closes it."""
        ...

    def commit(self) -> None:
        """Make all staged records visible atomically; an exception commits nothing."""
        ...

    def abort(self) -> None:
        """Discard every private record without changing previously visible state."""
        ...


class TensorPackStagedSink(Protocol):
    """Caller-owned private staging and create-once publication boundary."""

    def open_staging(self) -> BinaryIO:
        """Open a new private writable stage."""
        ...

    def open_staged_source(self) -> BinaryIO:
        """Reopen the complete private stage as a bounded readable source."""
        ...

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        """Atomically publish only if absent; an exception publishes nothing."""
        ...

    def abort(self) -> None:
        """Discard private staging without changing a publication."""
        ...


@dataclass(frozen=True, slots=True)
class _RecordSourceSnapshot:
    name: str
    name_bytes: bytes
    dtype: TensorDType
    shape: tuple[int, ...]
    payload_byte_count: int
    open_payload: Callable[[], BinaryIO]


def _snapshot_budget(value: object) -> TensorPackResourceBudget:
    if type(value) is not TensorPackResourceBudget:
        raise CanonicalReferenceError("operation needs a canonical TensorPack resource budget")
    return TensorPackResourceBudget(
        maximum_file_byte_count=value.maximum_file_byte_count,
        maximum_tensor_count=value.maximum_tensor_count,
        maximum_total_payload_byte_count=value.maximum_total_payload_byte_count,
    )


def _snapshot_record_source(value: object) -> _RecordSourceSnapshot:
    if type(value) is not TensorRecordSource:
        raise CanonicalReferenceError("writer needs canonical TensorRecordSource values")
    name = value.name
    dtype = value.dtype
    shape = value.shape
    payload_byte_count = value.payload_byte_count
    open_payload = value.open_payload
    _validate_record_metadata(name, dtype, shape, payload_byte_count)
    if not callable(open_payload):
        raise CanonicalReferenceError("record source needs a callable payload opener")
    return _RecordSourceSnapshot(
        name, canonical_name_bytes(name), dtype, shape, payload_byte_count, open_payload
    )


def _abort_preserving_primary(
    sink: TensorPackStagedRecordSink | TensorPackStagedSink,
) -> None:
    with suppress(BaseException):
        sink.abort()


@contextmanager
def _closing_preserving_primary(stream: BinaryIO) -> Iterator[BinaryIO]:
    try:
        yield stream
    except BaseException:
        with suppress(BaseException):
            stream.close()
        raise
    else:
        stream.close()


class _Reader:
    def __init__(self, source: BinaryIO, size: int, budget: TensorPackResourceBudget) -> None:
        if not callable(getattr(source, "read", None)):
            raise CanonicalReferenceError("TensorPack source must provide binary reads")
        self.source = source
        self.size = _require_u64(size, "authenticated file byte count", CanonicalReferenceError)
        if self.size > budget.maximum_file_byte_count:
            raise TensorPackFormatError("TensorPack exceeds the file resource budget")
        self.budget = budget
        self.offset = 0
        self.payload_total = 0
        self.sha256 = hashlib.sha256()

    def _admit(self, count: int, role: str) -> None:
        end = _checked_u64_add(self.offset, count, f"{role} extent", TensorPackFormatError)
        if end > self.size:
            raise TensorPackFormatError(f"truncated {role}")

    def _chunks(self, count: int, role: str) -> Iterator[bytes]:
        remaining = count
        while remaining:
            request = min(remaining, _CHUNK_BYTES)
            chunk = self.source.read(request)
            if type(chunk) is not bytes:
                raise CanonicalReferenceError("TensorPack source must return immutable bytes")
            if not chunk:
                raise TensorPackFormatError(f"truncated {role}")
            if len(chunk) > request:
                raise CanonicalReferenceError("TensorPack source exceeded the requested extent")
            self.offset = _checked_u64_add(
                self.offset, len(chunk), f"{role} offset", TensorPackFormatError
            )
            self.sha256.update(chunk)
            remaining -= len(chunk)
            yield chunk

    def exact(self, count: int, role: str) -> bytes:
        self._admit(count, role)
        return b"".join(self._chunks(count, role))

    def discard(self, count: int, role: str) -> None:
        self._admit(count, role)
        for _chunk in self._chunks(count, role):
            pass

    def payload(
        self,
        count: int,
        crc32: int,
        retain: bool,
        open_destination: Callable[[], BinaryIO] | None = None,
    ) -> bytearray | None:
        new_total = _checked_u64_add(
            self.payload_total, count, "total payload byte count", TensorPackFormatError
        )
        if new_total > self.budget.maximum_total_payload_byte_count:
            raise TensorPackFormatError("TensorPack exceeds the total-payload resource budget")
        self._admit(count, "tensor payload")
        retained: bytearray | None = None
        if retain:
            if count > sys.maxsize:
                raise TensorPackFormatError(
                    "retained payload checked-arithmetic overflow at the implementation "
                    "allocation limit"
                )
            try:
                retained = bytearray(count)
            except OverflowError as error:
                raise TensorPackFormatError(
                    "retained payload checked-arithmetic overflow at the implementation "
                    "allocation limit"
                ) from error
        destination = open_destination() if open_destination is not None else None
        target_offset = 0
        observed_crc32 = 0
        destination_context = (
            _closing_preserving_primary(destination) if destination is not None else nullcontext()
        )
        with destination_context:
            output = _Output(destination) if destination is not None else None
            for chunk in self._chunks(count, "tensor payload"):
                observed_crc32 = binascii.crc32(chunk, observed_crc32)
                if retained is not None:
                    retained[target_offset : target_offset + len(chunk)] = chunk
                    target_offset += len(chunk)
                if output is not None:
                    output.write(chunk)
            if observed_crc32 & MAXIMUM_U32 != crc32:
                raise TensorPackFormatError("payload CRC-32/ISO-HDLC mismatch")
        self.payload_total = new_total
        return retained

    def finish(self, expected_sha256: str | None = None) -> str:
        if self.offset != self.size:
            raise TensorPackFormatError("trailing bytes after the declared tensors")
        trailing = self.source.read(1)
        if type(trailing) is not bytes:
            raise CanonicalReferenceError("TensorPack source must return immutable bytes")
        if trailing:
            raise TensorPackFormatError("trailing bytes after authenticated file extent")
        observed = self.sha256.hexdigest()
        if expected_sha256 is not None and not hmac.compare_digest(observed, expected_sha256):
            raise TensorPackFormatError("complete-file SHA-256 mismatch")
        return observed


class _Output:
    def __init__(self, sink: BinaryIO) -> None:
        if not callable(getattr(sink, "write", None)):
            raise CanonicalReferenceError("TensorPack staging stream must provide binary writes")
        self.sink = sink
        self.offset = 0
        self.sha256 = hashlib.sha256()

    def write(self, payload: bytes) -> None:
        end = _checked_u64_add(self.offset, len(payload), "writer offset", CanonicalReferenceError)
        view = memoryview(payload)
        written_total = 0
        while written_total < len(view):
            written = self.sink.write(view[written_total:])
            if type(written) is not int or not 0 < written <= len(view) - written_total:
                raise CanonicalReferenceError("TensorPack staging stream made no forward progress")
            self.sha256.update(view[written_total : written_total + written])
            written_total += written
        self.offset = end


def _source_chunks(source: _RecordSourceSnapshot) -> Iterator[bytes]:
    stream = source.open_payload()
    if not callable(getattr(stream, "read", None)) or not callable(getattr(stream, "close", None)):
        raise CanonicalReferenceError("payload opener must return a closable binary stream")
    remaining = source.payload_byte_count
    with _closing_preserving_primary(stream):
        while remaining:
            chunk = stream.read(min(remaining, _CHUNK_BYTES))
            if type(chunk) is not bytes or not chunk or len(chunk) > remaining:
                raise CanonicalReferenceError("payload source violates its exact byte bound")
            remaining -= len(chunk)
            yield chunk
        trailing = stream.read(1)
        if type(trailing) is not bytes or trailing:
            raise CanonicalReferenceError("payload source violates its exact byte bound")


__all__ = ["TensorPackStagedRecordSink", "TensorPackStagedSink"]
