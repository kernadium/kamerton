"""Checked narrowing and immutable-preflight regressions for TensorPack streams."""

import importlib
import struct
import sys
from collections.abc import Iterator
from io import BytesIO
from typing import BinaryIO, cast

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT,
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
    decode_tensorpack,
    encode_tensorpack,
    read_tensorpack_record,
    read_tensorpack_record_from_stream,
    stage_tensorpack_stream,
    tensorpack_sha256,
    write_tensorpack_stream,
)

_PAYLOAD_OFFSET = 128
_MUTATED_SOURCE_BYTE_COUNT = 1000


def _budget(
    *,
    maximum_file_byte_count: int = 1 << 20,
    maximum_total_payload_byte_count: int = 1 << 19,
) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=32,
        maximum_total_payload_byte_count=maximum_total_payload_byte_count,
    )


def _record() -> TensorRecord:
    return TensorRecord(name="a", dtype=TensorDType.UINT8, shape=(3,), payload=b"abc")


class _CountingSource(BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.returned_byte_count = 0

    def read(self, size: int | None = -1, /) -> bytes:
        chunk = super().read(size)
        self.returned_byte_count += len(chunk)
        return chunk


class _UnopenedStagedSink:
    def __init__(self) -> None:
        self.staging_open_count = 0
        self.abort_count = 0

    def open_staging(self) -> BinaryIO:
        self.staging_open_count += 1
        return BytesIO()

    def open_staged_source(self) -> BinaryIO:
        raise AssertionError("resource refusal must precede staged-source reads")

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        del receipt
        raise AssertionError("staging alone never publishes")

    def abort(self) -> None:
        self.abort_count += 1


class WhenCallerOwnedSourceMetadataMutates:
    def should_keep_the_snapshot_when_the_iterable_shrinks_metadata_after_capture(self) -> None:
        # Given: a source exceeds the payload budget before its iterable shrinks caller metadata
        source_record = TensorRecordSource(
            name="a",
            dtype=TensorDType.UINT8,
            shape=(_MUTATED_SOURCE_BYTE_COUNT,),
            payload_byte_count=_MUTATED_SOURCE_BYTE_COUNT,
            open_payload=lambda: BytesIO(bytes(_MUTATED_SOURCE_BYTE_COUNT)),
        )
        sink = _UnopenedStagedSink()

        def mutating_records() -> Iterator[TensorRecordSource]:
            yield source_record
            object.__setattr__(source_record, "shape", (1,))
            object.__setattr__(source_record, "payload_byte_count", 1)

        # When: complete preflight resumes the caller's iterable after capturing the source
        # Then: its immutable snapshot still produces the original resource-budget rejection
        with pytest.raises(CanonicalReferenceError, match="writer payload resource budget"):
            stage_tensorpack_stream(
                sink,
                mutating_records(),
                resource_budget=_budget(maximum_total_payload_byte_count=1),
            )
        assert source_record.payload_byte_count == 1
        assert sink.staging_open_count == 0
        assert sink.abort_count == 1


class WhenRetainedPayloadReachesPythonAllocationBoundary:
    def should_refuse_index_width_overflow_before_allocation_or_transfer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid u64 metadata declares one more byte than Python can index
        mutated = bytearray(encode_tensorpack((_record(),)))
        retained_byte_count = sys.maxsize + 1
        struct.pack_into("<Q", mutated, 40, retained_byte_count)
        struct.pack_into("<Q", mutated, 48, retained_byte_count)
        struct.pack_into("<Q", mutated, 64, retained_byte_count)
        payload = bytes(mutated)
        source = _CountingSource(payload)
        allocations: list[int] = []
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def tracked_bytearray(byte_count: int) -> bytearray:
            allocations.append(byte_count)
            return bytearray(byte_count)

        monkeypatch.setattr(bounded_io, "bytearray", tracked_bytearray, raising=False)

        # When: a named read would retain that payload in a Python bytearray
        # Then: the declared checked-arithmetic rejection precedes allocation and transfer
        with pytest.raises(TensorPackFormatError, match="checked-arithmetic overflow"):
            read_tensorpack_record_from_stream(
                source,
                "a",
                expected_file_byte_count=_PAYLOAD_OFFSET + retained_byte_count,
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(
                    maximum_file_byte_count=_PAYLOAD_OFFSET + retained_byte_count,
                    maximum_total_payload_byte_count=retained_byte_count,
                ),
            )
        assert allocations == []
        assert source.returned_byte_count == _PAYLOAD_OFFSET

    def should_convert_bytearray_overflow_to_the_declared_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: Python's allocation boundary reports overflow for an admitted retained payload
        payload = encode_tensorpack((_record(),))
        source = _CountingSource(payload)
        allocation_failure = OverflowError("simulated Py_ssize_t narrowing")
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def overflowing_bytearray(_byte_count: int) -> bytearray:
            raise allocation_failure

        monkeypatch.setattr(bounded_io, "bytearray", overflowing_bytearray, raising=False)

        # When: the named reader reaches the retained-payload allocation boundary
        # Then: a typed checked-arithmetic rejection preserves the runtime cause
        with pytest.raises(TensorPackFormatError, match="checked-arithmetic overflow") as observed:
            read_tensorpack_record_from_stream(
                source,
                "a",
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(),
            )
        assert observed.value.__cause__ is allocation_failure
        assert source.returned_byte_count == _PAYLOAD_OFFSET


@pytest.mark.parametrize(
    "file_budget",
    [
        pytest.param(31, id="shorter-than-file-header"),
        pytest.param(32, id="no-room-for-record-metadata"),
    ],
)
def test_should_refuse_payload_access_when_the_writer_file_budget_cannot_fit_metadata(
    file_budget: int,
) -> None:
    # Given: a file budget unable to hold either the header or one minimum record.
    opened: list[bool] = []

    def open_payload() -> BinaryIO:
        opened.append(True)
        return BytesIO(b"abc")

    record = TensorRecordSource(
        name="a",
        dtype=TensorDType.UINT8,
        shape=(3,),
        payload_byte_count=3,
        open_payload=open_payload,
    )
    sink = _UnopenedStagedSink()
    # When: the staged writer preflights the file extent.
    # Then: refusal precedes payload access and staging publication.
    with pytest.raises(CanonicalReferenceError, match="writer file resource budget"):
        write_tensorpack_stream(
            sink, (record,), resource_budget=_budget(maximum_file_byte_count=file_budget)
        )
    assert opened == []
    assert sink.staging_open_count == 0 and sink.abort_count == 1


def test_should_refuse_whole_bytes_adapters_when_custody_or_extent_is_invalid() -> None:
    # Given: the bounded compatibility APIs, not their explicitly streamed alternatives.
    oversized = bytes(WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT + 1)
    # When: each bounded compatibility API receives a mutable or oversized input.
    # Then: its specific immutable-custody or adapter-limit refusal is preserved.
    for payload in (bytearray(b"abc"), oversized):
        # Negative control: the static bytes signature is bypassed to exercise immutable custody.
        supplied = cast(bytes, payload)
        message = "immutable bytes" if isinstance(payload, bytearray) else "adapter limit"
        with pytest.raises((TypeError, CanonicalReferenceError), match=message):
            tensorpack_sha256(supplied)
        with pytest.raises(CanonicalReferenceError, match=message):
            decode_tensorpack(supplied, expected_sha256="0" * 64, resource_budget=_budget())
        with pytest.raises(CanonicalReferenceError, match=message):
            read_tensorpack_record(
                supplied, "a", expected_sha256="0" * 64, resource_budget=_budget()
            )


def test_should_refuse_the_whole_bytes_writer_when_a_record_has_foreign_identity() -> None:
    # Given: an iterable containing a value outside the canonical closed TensorRecord type.
    # Negative control: a cast must not confer runtime authority on a foreign record.
    # When: the compatibility writer receives that unrelated record.
    # Then: the exact native record boundary refuses before encoding.
    with pytest.raises(CanonicalReferenceError, match="canonical TensorRecord values"):
        encode_tensorpack((cast(TensorRecord, object()),))


def test_should_refuse_payload_arithmetic_overflow_when_uint64_shape_exceeds_bytes() -> None:
    # Given: one uint64 tensor has MAX_U64 logical elements
    # When: immutable record construction derives its payload byte count
    # Then: checked arithmetic refuses overflow before inspecting payload length
    with pytest.raises(CanonicalReferenceError, match="overflows"):
        TensorRecord(name="a", dtype=TensorDType.UINT64, shape=((1 << 64) - 1,), payload=b"")
