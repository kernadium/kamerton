"""Authenticated TensorPack v1 facade delegating wire mechanics to kamerton_canonical."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import tempfile
from collections.abc import Buffer, Sequence
from contextlib import suppress
from functools import partial
from io import BytesIO
from itertools import pairwise
from pathlib import Path
from typing import BinaryIO, NoReturn, cast

from kamerton_canonical.errors import ArtifactTransactionError, CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorPackFormatError as CanonicalTensorPackFormatError,
)
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecordSource,
    encode_tensor_records,
    hash_tensorpack_stream,
    read_tensorpack_stream,
    tensorpack_inventory,
    write_tensorpack_stream,
)

from .errors import TensorPackErrorCode, TensorPackFormatError
from .records import (
    ResourceBudget,
    TensorPack,
    TensorRecord,
    TensorRecordExtent,
    _from_canonical_record,
    _to_canonical_budget,
    _to_canonical_record,
)

_MAXIMUM_UNSIGNED_32 = (1 << 32) - 1
_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1
_STREAM_CHUNK_BYTES = 1 << 16
_CANONICAL_NAME = re.compile(rb"[a-z][a-z0-9_]*(?:\.(?:[a-z][a-z0-9_]*|[0-9]+))*\Z")
_LOWER_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)


def hash_tensor_pack(
    source: BinaryIO,
    *,
    expected_file_byte_count: int,
    resource_budget: ResourceBudget,
) -> str:
    """Hash one exact bounded stream via the shared canonical TensorPack hasher."""

    if type(expected_file_byte_count) is not int or not (
        0 <= expected_file_byte_count <= _MAXIMUM_UNSIGNED_64
    ):
        raise TensorPackFormatError("expected TensorPack file byte count is outside unsigned-64")
    budget = _to_canonical_budget(resource_budget)
    if expected_file_byte_count > budget.maximum_file_byte_count:
        raise TensorPackFormatError(
            "TensorPack exceeds the file resource budget",
            TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED,
        )
    try:
        return hash_tensorpack_stream(
            source,
            expected_file_byte_count=expected_file_byte_count,
            resource_budget=budget,
        )
    except MemoryError as error:
        raise TensorPackFormatError(
            "TensorPack hash buffer allocation failed",
            TensorPackErrorCode.HASH_BUFFER_ALLOCATION_FAILED,
        ) from error
    except OSError as error:
        raise TensorPackFormatError(
            "TensorPack hash source read failed",
            TensorPackErrorCode.STREAM_IO_FAILED,
        ) from error
    except (CanonicalTensorPackFormatError, CanonicalReferenceError) as error:
        _reraise_canonical_error(error)


def read_tensor_pack(
    serialized: Buffer | BinaryIO,
    expected_sha256: str,
    budget: ResourceBudget,
) -> TensorPack:
    """Authenticate and decode every record through the shared canonical reader."""

    _require_expected_sha256(expected_sha256)
    canonical_budget = _to_canonical_budget(budget)
    raw = _snapshot_source_bytes(serialized, canonical_budget.maximum_file_byte_count)
    try:
        decoded = read_tensorpack_stream(
            BytesIO(raw),
            expected_file_byte_count=len(raw),
            expected_sha256=expected_sha256,
            resource_budget=canonical_budget,
        )
        return TensorPack(tuple(_from_canonical_record(item) for item in decoded))
    except MemoryError as error:
        raise TensorPackFormatError(
            "decoded TensorPack buffer allocation failed",
            TensorPackErrorCode.DECODED_BUFFER_ALLOCATION_FAILED,
        ) from error
    except (CanonicalTensorPackFormatError, CanonicalReferenceError) as error:
        _reraise_canonical_error(error)


def read_tensor_pack_inventory(
    serialized: Buffer | BinaryIO,
    expected_sha256: str,
    budget: ResourceBudget,
) -> tuple[TensorRecordExtent, ...]:
    """Project physical extents through the shared canonical inventory validator."""

    _require_expected_sha256(expected_sha256)
    canonical_budget = _to_canonical_budget(budget)
    raw = _snapshot_source_bytes(serialized, canonical_budget.maximum_file_byte_count)
    try:
        return tensorpack_inventory(raw, expected_sha256, canonical_budget)
    except MemoryError as error:
        raise TensorPackFormatError(
            "decoded TensorPack buffer allocation failed",
            TensorPackErrorCode.DECODED_BUFFER_ALLOCATION_FAILED,
        ) from error
    except (
        CanonicalTensorPackFormatError,
        CanonicalReferenceError,
        ArtifactTransactionError,
    ) as error:
        _reraise_canonical_error(error)


def read_record(
    serialized: Buffer | BinaryIO,
    expected_sha256: str,
    name: str,
    budget: ResourceBudget,
) -> TensorRecord:
    """Retain one named payload after authenticating and validating the complete file."""

    _require_canonical_requested_name(name)
    return read_tensor_pack(serialized, expected_sha256, budget).find(name)


def encode(records: Sequence[TensorRecord], budget: ResourceBudget) -> bytes:
    """Preflight, encode, and reread-verify records via the shared canonical encoder."""

    canonical_budget = _to_canonical_budget(budget)
    captured = _capture_exact_records(records, canonical_budget)
    try:
        return encode_tensor_records(
            tuple(_to_canonical_record(item) for item in captured),
            canonical_budget,
        )
    except MemoryError as error:
        raise TensorPackFormatError(
            "encoded TensorPack buffer allocation failed",
            TensorPackErrorCode.ENCODED_BUFFER_ALLOCATION_FAILED,
        ) from error
    except (CanonicalTensorPackFormatError, CanonicalReferenceError) as error:
        _reraise_canonical_error(error)


def write_tensor_pack(
    records: Sequence[TensorRecord],
    destination: str | os.PathLike[str],
    budget: ResourceBudget,
) -> str:
    """Publish one fully verified TensorPack artifact atomically without overwrite."""

    canonical_budget = _to_canonical_budget(budget)
    captured = _capture_exact_records(records, canonical_budget)
    try:
        target = Path(destination)
    except TypeError as error:
        raise TensorPackFormatError(
            "TensorPack publication destination must be a filesystem path",
            TensorPackErrorCode.INVALID_FORMAT,
        ) from error
    sources = tuple(
        TensorRecordSource(
            name=canonical.name,
            dtype=canonical.dtype,
            shape=canonical.shape,
            payload_byte_count=len(canonical.payload),
            open_payload=partial(BytesIO, canonical.payload),
        )
        for canonical in (_to_canonical_record(item) for item in captured)
    )
    sink = _CreateOnceFileSink(target)
    try:
        receipt = write_tensorpack_stream(sink, sources, resource_budget=canonical_budget)
        return receipt.sha256
    except TensorPackFormatError:
        raise
    except MemoryError as error:
        raise TensorPackFormatError(
            "encoded TensorPack buffer allocation failed",
            TensorPackErrorCode.ENCODED_BUFFER_ALLOCATION_FAILED,
        ) from error
    except OSError as error:
        raise TensorPackFormatError(
            "TensorPack publication stage I/O failed",
            TensorPackErrorCode.STREAM_IO_FAILED,
        ) from error
    except (CanonicalTensorPackFormatError, CanonicalReferenceError) as error:
        _reraise_canonical_error(error)


class _SyncingStageWriter:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream

    def write(self, data: Buffer) -> int:
        return self._stream.write(data)

    def close(self) -> None:
        try:
            self._stream.flush()
            os.fsync(self._stream.fileno())
        finally:
            self._stream.close()


class _CreateOnceFileSink:
    def __init__(self, target: Path) -> None:
        self._target = target
        self._temporary: Path | None = None

    def open_staging(self) -> BinaryIO:
        try:
            descriptor, raw_path = tempfile.mkstemp(
                dir=self._target.parent,
                prefix=f".{self._target.name}.tensorpack-",
            )
            self._temporary = Path(raw_path)
            handle = os.fdopen(descriptor, "w+b")
        except OSError as error:
            raise TensorPackFormatError(
                "TensorPack publication stage I/O failed",
                TensorPackErrorCode.STREAM_IO_FAILED,
            ) from error
        return cast("BinaryIO", _SyncingStageWriter(cast("BinaryIO", handle)))

    def open_staged_source(self) -> BinaryIO:
        if self._temporary is None:
            raise TensorPackFormatError("TensorPack publication stage is missing")
        try:
            return self._temporary.open("rb")
        except OSError as error:
            raise TensorPackFormatError(
                "TensorPack publication stage I/O failed",
                TensorPackErrorCode.STREAM_IO_FAILED,
            ) from error

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        if self._temporary is None:
            raise TensorPackFormatError("TensorPack publication stage is missing")
        try:
            actual_size, actual_sha256 = _measure_staged_file(self._temporary)
            if actual_size != receipt.file_byte_count or not hmac.compare_digest(
                actual_sha256, receipt.sha256
            ):
                raise TensorPackFormatError("TensorPack publication receipt is invalid")
            os.link(self._temporary, self._target)
        except TensorPackFormatError:
            raise
        except FileExistsError as error:
            raise TensorPackFormatError(
                "TensorPack destination already exists",
                TensorPackErrorCode.DESTINATION_ALREADY_EXISTS,
            ) from error
        except OSError as error:
            raise TensorPackFormatError(
                "TensorPack create-once publication failed",
                TensorPackErrorCode.STREAM_IO_FAILED,
            ) from error
        finally:
            self.abort()

    def abort(self) -> None:
        if self._temporary is not None:
            path = self._temporary
            self._temporary = None
            with suppress(OSError):
                path.unlink(missing_ok=True)


def _measure_staged_file(path: Path) -> tuple[int, str]:
    digest = hashlib.sha256()
    byte_count = 0
    with path.open("rb") as handle:
        while chunk := handle.read(_STREAM_CHUNK_BYTES):
            byte_count += len(chunk)
            digest.update(chunk)
        if os.fstat(handle.fileno()).st_size != byte_count:
            raise TensorPackFormatError("TensorPack publication receipt is invalid")
    return byte_count, digest.hexdigest()


def _snapshot_source_bytes(source: Buffer | BinaryIO, maximum_file_bytes: int) -> bytes:
    view = _byte_view(source)
    if view is not None:
        if view.nbytes > maximum_file_bytes:
            raise TensorPackFormatError(
                "TensorPack exceeds the file resource budget",
                TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED,
            )
        try:
            return bytes(view)
        except MemoryError as error:
            raise TensorPackFormatError(
                "decoded TensorPack buffer allocation failed",
                TensorPackErrorCode.DECODED_BUFFER_ALLOCATION_FAILED,
            ) from error
    return _read_bounded_stream(cast("BinaryIO", source), maximum_file_bytes)


def _read_bounded_stream(source: BinaryIO, maximum_file_bytes: int) -> bytes:
    chunks = bytearray()
    while True:
        remaining = maximum_file_bytes - len(chunks)
        request = min(_STREAM_CHUNK_BYTES, remaining + 1)
        try:
            chunk = source.read(request)
        except MemoryError as error:
            raise TensorPackFormatError(
                "TensorPack source read allocation failed",
                TensorPackErrorCode.DECODED_BUFFER_ALLOCATION_FAILED,
            ) from error
        except (AttributeError, OSError, TypeError, ValueError) as error:
            raise TensorPackFormatError(
                "TensorPack source read failed",
                TensorPackErrorCode.STREAM_IO_FAILED,
            ) from error
        if type(chunk) is not bytes:
            raise TensorPackFormatError(
                "TensorPack source stream returned a non-bytes value",
                TensorPackErrorCode.STREAM_IO_FAILED,
            )
        if len(chunk) > request:
            raise TensorPackFormatError(
                "TensorPack source stream exceeded its requested read bound",
                TensorPackErrorCode.STREAM_IO_FAILED,
            )
        if not chunk:
            return bytes(chunks)
        if len(chunk) > remaining:
            raise TensorPackFormatError(
                "TensorPack exceeds the file resource budget",
                TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED,
            )
        chunks.extend(chunk)


def _capture_exact_records(
    records: Sequence[TensorRecord],
    budget: TensorPackResourceBudget,
) -> tuple[TensorRecord, ...]:
    try:
        supplied_count = len(records)
    except (MemoryError, OverflowError, TypeError) as error:
        raise TensorPackFormatError(
            "TensorPack record collection has no representable length",
            TensorPackErrorCode.TENSOR_COUNT_OVERFLOW,
        ) from error
    if supplied_count > _MAXIMUM_UNSIGNED_32:
        raise TensorPackFormatError(
            "TensorPack tensor count exceeds unsigned-32",
            TensorPackErrorCode.TENSOR_COUNT_OVERFLOW,
        )
    if supplied_count > budget.maximum_tensor_count:
        raise TensorPackFormatError(
            "TensorPack tensor count exceeds the resource budget",
            TensorPackErrorCode.TENSOR_COUNT_RESOURCE_BUDGET_EXCEEDED,
        )
    iterator = iter(records)
    captured: list[TensorRecord] = []
    for _ in range(supplied_count):
        try:
            item = next(iterator)
        except StopIteration as error:
            raise TensorPackFormatError(
                "TensorPack record collection changed during capture"
            ) from error
        if type(item) is not TensorRecord:
            raise TensorPackFormatError("TensorPack writer requires exact TensorRecord values")
        captured.append(item)
    try:
        next(iterator)
    except StopIteration:
        pass
    else:
        raise TensorPackFormatError("TensorPack record collection changed during capture")
    ordered = tuple(sorted(captured, key=lambda item: item.name.encode("ascii")))
    if any(left.name == right.name for left, right in pairwise(ordered)):
        raise TensorPackFormatError(
            "duplicate TensorPack tensor name",
            TensorPackErrorCode.DUPLICATE_TENSOR_NAME,
        )
    return ordered


def _byte_view(source: object) -> memoryview | None:
    try:
        view = memoryview(cast("Buffer", source))
    except TypeError:
        return None
    try:
        return view.cast("B")
    except TypeError as error:
        raise TensorPackFormatError("TensorPack input buffer must be contiguous bytes") from error


def _require_expected_sha256(expected_sha256: str) -> None:
    if type(expected_sha256) is not str or _LOWER_SHA256.fullmatch(expected_sha256) is None:
        raise TensorPackFormatError(
            "expected SHA-256 must have 64 lowercase hexadecimal digits",
            TensorPackErrorCode.INVALID_EXPECTED_SHA256,
        )


def _require_canonical_requested_name(name: str) -> None:
    if type(name) is not str:
        raise TensorPackFormatError("requested TensorPack tensor name must be a string")
    try:
        encoded = name.encode("ascii")
    except UnicodeEncodeError as error:
        raise TensorPackFormatError(
            "requested TensorPack tensor name is not canonical ASCII"
        ) from error
    if _CANONICAL_NAME.fullmatch(encoded) is None:
        raise TensorPackFormatError("requested TensorPack tensor name is not canonical")


def _reraise_canonical_error(error: BaseException) -> NoReturn:
    message = str(error)
    lower = message.lower()
    if "sha-256 mismatch" in lower:
        code = TensorPackErrorCode.COMPLETE_FILE_SHA256_MISMATCH
    elif "file resource budget" in lower:
        code = TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED
    elif "tensor count exceeds" in lower:
        code = TensorPackErrorCode.TENSOR_COUNT_RESOURCE_BUDGET_EXCEEDED
    elif "payload resource budget" in lower or "total payload byte count" in lower:
        code = TensorPackErrorCode.PAYLOAD_RESOURCE_BUDGET_EXCEEDED
    elif "duplicate tensor" in lower:
        code = TensorPackErrorCode.DUPLICATE_TENSOR_NAME
    elif "must return immutable bytes" in lower or "exceeded the requested extent" in lower:
        code = TensorPackErrorCode.STREAM_IO_FAILED
    else:
        code = TensorPackErrorCode.INVALID_FORMAT
    raise TensorPackFormatError(message, code) from error
