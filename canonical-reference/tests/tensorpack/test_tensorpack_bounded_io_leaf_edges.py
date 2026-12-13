"""Exact port-contract controls for TensorPack bounded-I/O leaves."""

from __future__ import annotations

from collections.abc import Callable
from io import BytesIO
from typing import BinaryIO, cast

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    PrivateArtifactCapture,
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
    hash_tensorpack_stream,
    write_tensorpack_stream,
)
from kamerton_canonical.tensorpack import _bounded_io as bounded_io
from kamerton_canonical.tensorpack.errors import TensorPackFormatError


def _budget() -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=64,
        maximum_tensor_count=1,
        maximum_total_payload_byte_count=64,
    )


class _ReadValue:
    def __init__(self, value: object) -> None:
        self.value = value

    def read(self, _size: int = -1, /) -> object:
        return self.value

    def close(self) -> None:
        pass


class _WriteValue:
    def __init__(self, value: object) -> None:
        self.value = value

    def write(self, _payload: memoryview, /) -> object:
        return self.value


class _SequenceRead:
    def __init__(self, values: tuple[object, ...]) -> None:
        self._values = iter(values)

    def read(self, _size: int = -1, /) -> object:
        return next(self._values)

    def close(self) -> None:
        pass


class WhenBoundedInputsAreSnapshotted:
    def should_refuse_a_foreign_resource_budget(self) -> None:
        # Given: a structural impostor at the immutable resource-budget boundary
        # When: bounded I/O snapshots it
        # Then: only the canonical exact budget type is admitted
        with pytest.raises(CanonicalReferenceError, match="canonical TensorPack resource budget"):
            bounded_io._snapshot_budget(object())

    def should_refuse_a_foreign_record_source(self) -> None:
        # Given: a structural impostor at the immutable record-source boundary
        # When: bounded I/O snapshots it
        # Then: only the canonical exact source type is admitted
        with pytest.raises(CanonicalReferenceError, match="canonical TensorRecordSource"):
            bounded_io._snapshot_record_source(object())

    def should_refuse_a_record_source_with_a_forged_noncallable_opener(self) -> None:
        # Given: a valid source record forged after construction to carry no callable opener
        source = TensorRecordSource(
            name="tensor",
            dtype=TensorDType.UINT8,
            shape=(1,),
            payload_byte_count=1,
            open_payload=lambda: BytesIO(b"x"),
        )
        object.__setattr__(source, "open_payload", object())

        # When: the writer snapshots metadata and its opener
        # Then: no later payload read can depend on a foreign value
        with pytest.raises(CanonicalReferenceError, match="callable payload opener"):
            bounded_io._snapshot_record_source(source)


class WhenTheBoundedReaderPortIsMalformed:
    def should_refuse_a_source_without_binary_reads(self) -> None:
        # Given: an object without the required binary read operation
        # When: a bounded reader is constructed
        # Then: it refuses before retaining the source
        with pytest.raises(CanonicalReferenceError, match="must provide binary reads"):
            bounded_io._Reader(cast(BinaryIO, object()), 1, _budget())

    @pytest.mark.parametrize(
        ("value", "message"),
        (
            pytest.param(bytearray(b"x"), "immutable bytes", id="mutable-bytearray"),
            pytest.param(b"", "truncated payload", id="empty"),
            pytest.param(b"xx", "exceeded the requested extent", id="oversized"),
        ),
    )
    def should_refuse_a_nonbinary_or_nonprogressing_chunk(
        self, value: object, message: str
    ) -> None:
        # Given: a declared one-byte file whose source violates the first bounded read
        reader = bounded_io._Reader(cast(BinaryIO, _ReadValue(value)), 1, _budget())

        # When: an exact one-byte payload is requested
        # Then: the malformed chunk refuses
        with pytest.raises((CanonicalReferenceError, TensorPackFormatError), match=message):
            reader.exact(1, "payload")

    @pytest.mark.parametrize(
        ("source", "message"),
        (
            pytest.param(
                _SequenceRead((b"x", bytearray())),
                "immutable bytes",
                id="mutable-trailer",
            ),
            pytest.param(BytesIO(b"xy"), "authenticated file extent", id="hidden-trailer"),
        ),
    )
    def should_refuse_a_malformed_or_hidden_trailing_read(
        self, source: BinaryIO, message: str
    ) -> None:
        # Given: a one-byte declared file with a malformed or nonempty trailing response
        reader = bounded_io._Reader(source, 1, _budget())
        assert reader.exact(1, "payload") == b"x"

        # When: complete-file finalization inspects the byte after the extent
        # Then: the source contract violation refuses
        with pytest.raises((CanonicalReferenceError, TensorPackFormatError), match=message):
            reader.finish()


class WhenTheBoundedWriterPortIsMalformed:
    def should_refuse_a_sink_without_binary_writes(self) -> None:
        # Given: an object without the required binary write operation
        # When: a bounded writer is constructed
        # Then: it refuses before retaining the sink
        with pytest.raises(CanonicalReferenceError, match="must provide binary writes"):
            bounded_io._Output(cast(BinaryIO, object()))

    @pytest.mark.parametrize(
        "written",
        (
            pytest.param(None, id="none"),
            pytest.param(False, id="boolean"),
            pytest.param(0, id="zero"),
            pytest.param(2, id="oversized"),
        ),
    )
    def should_refuse_a_nonprogressing_or_oversized_write(self, written: object) -> None:
        # Given: a writer whose sink returns an invalid count for one byte
        output = bounded_io._Output(cast(BinaryIO, _WriteValue(written)))

        # When: the bounded writer emits that byte
        # Then: it refuses instead of advancing its digest or offset
        with pytest.raises(CanonicalReferenceError, match="made no forward progress"):
            output.write(b"x")


class WhenARecordPayloadSourceIsMalformed:
    def should_refuse_an_opener_result_without_read_and_close(self) -> None:
        # Given: a snapped source whose opener returns a foreign object
        source = bounded_io._RecordSourceSnapshot(
            "tensor",
            b"tensor",
            TensorDType.UINT8,
            (1,),
            1,
            lambda: cast(BinaryIO, object()),
        )

        # When: payload iteration opens the source
        # Then: it refuses before entering cleanup or yielding bytes
        with pytest.raises(CanonicalReferenceError, match="closable binary stream"):
            tuple(bounded_io._source_chunks(source))

    @pytest.mark.parametrize(
        ("value", "message"),
        (
            pytest.param(bytearray(b"x"), "exact byte bound", id="mutable"),
            pytest.param(b"", "exact byte bound", id="empty"),
            pytest.param(b"xx", "exact byte bound", id="oversized"),
        ),
    )
    def should_refuse_a_payload_chunk_that_violates_its_bound(
        self, value: object, message: str
    ) -> None:
        # Given: a one-byte source whose first payload response is malformed
        source = bounded_io._RecordSourceSnapshot(
            "tensor",
            b"tensor",
            TensorDType.UINT8,
            (1,),
            1,
            lambda: cast(BinaryIO, _ReadValue(value)),
        )

        # When: exact payload iteration consumes the first chunk
        # Then: malformed bytes or extent refuses
        with pytest.raises(CanonicalReferenceError, match=message):
            tuple(bounded_io._source_chunks(source))


def _one_byte_source(name: str, payloads: tuple[bytes, ...]) -> TensorRecordSource:
    opened = iter(payloads)
    return TensorRecordSource(
        name=name,
        dtype=TensorDType.UINT8,
        shape=(1,),
        payload_byte_count=1,
        open_payload=lambda: BytesIO(next(opened)),
    )


class WhenRecordsReceiptsOrWriterPassesAreMalformed:
    def should_refuse_a_tensor_record_whose_payload_is_mutable(self) -> None:
        # Given: a canonical name, dtype and shape beside a mutable payload buffer
        # When: the immutable record is constructed
        # Then: only exact immutable bytes can become a record payload
        with pytest.raises(CanonicalReferenceError, match="immutable bytes"):
            TensorRecord(
                name="tensor",
                dtype=TensorDType.UINT8,
                shape=(1,),
                payload=cast(bytes, bytearray(b"x")),
            )

    def should_refuse_a_record_source_constructed_without_a_callable_opener(self) -> None:
        # Given: valid source metadata whose opener is a byte string instead of a callable
        # When: the record source is constructed
        # Then: construction refuses before any writer can snapshot the source
        with pytest.raises(CanonicalReferenceError, match="callable payload opener"):
            TensorRecordSource(
                name="tensor",
                dtype=TensorDType.UINT8,
                shape=(1,),
                payload_byte_count=1,
                open_payload=cast(Callable[[], BinaryIO], b"x"),
            )

    @pytest.mark.parametrize(
        ("file_byte_count", "sha256"),
        (
            pytest.param(-1, "0" * 64, id="negative-byte-count"),
            pytest.param(True, "0" * 64, id="boolean-byte-count"),
            pytest.param(0, "A" * 64, id="uppercase-digest"),
        ),
    )
    def should_refuse_a_receipt_without_a_u64_count_and_lowercase_digest(
        self, file_byte_count: int, sha256: str
    ) -> None:
        # Given: one malformed publication receipt field
        # When: the write receipt is constructed
        # Then: the receipt refuses instead of authenticating a malformed publication
        with pytest.raises(CanonicalReferenceError, match="u64 byte count and lowercase SHA-256"):
            TensorPackWriteReceipt(file_byte_count=file_byte_count, sha256=sha256)

    def should_refuse_hashing_when_the_authenticated_file_extent_is_negative(self) -> None:
        # Given: an empty stream whose declared authenticated extent is negative
        # When: the bounded hasher admits the declared extent
        # Then: the extent is refused as a non-u64 value before any read
        with pytest.raises(CanonicalReferenceError, match="must be an unsigned u64"):
            hash_tensorpack_stream(
                BytesIO(b""), expected_file_byte_count=-1, resource_budget=_budget()
            )

    def should_refuse_writing_more_sources_than_the_tensor_budget_admits(self) -> None:
        # Given: two one-byte sources and a budget that admits a single tensor
        budget = TensorPackResourceBudget(
            maximum_file_byte_count=4096,
            maximum_tensor_count=1,
            maximum_total_payload_byte_count=64,
        )
        sources = (_one_byte_source("first", (b"x",)), _one_byte_source("second", (b"y",)))
        # When: the writer captures the ordered record extent
        # Then: the second source is refused before any byte is emitted
        with pytest.raises(CanonicalReferenceError, match="tensor count exceeds"):
            write_tensorpack_stream(PrivateArtifactCapture(), sources, resource_budget=budget)

    def should_refuse_a_payload_whose_bytes_change_between_writer_passes(self) -> None:
        # Given: one source whose second opening returns different bytes of the same length
        budget = TensorPackResourceBudget(
            maximum_file_byte_count=4096,
            maximum_tensor_count=1,
            maximum_total_payload_byte_count=64,
        )
        source = _one_byte_source("tensor", (b"\x00", b"\x01"))
        # When: the checksum pass and the emission pass read the payload separately
        # Then: the changed reopened payload is refused instead of publishing a wrong checksum
        with pytest.raises(CanonicalReferenceError, match="changed between writer passes"):
            write_tensorpack_stream(PrivateArtifactCapture(), (source,), resource_budget=budget)
