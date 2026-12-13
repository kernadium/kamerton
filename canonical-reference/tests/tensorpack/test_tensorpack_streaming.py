"""Bounded streaming and verified-publication controls for TensorPack v1."""

import hashlib
import importlib
import struct
from collections.abc import Callable
from io import BytesIO
from typing import BinaryIO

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
    encode_tensorpack,
    hash_tensorpack_stream,
    read_tensorpack_record_from_stream,
    read_tensorpack_stream,
    stage_tensorpack_stream,
    tensorpack_sha256,
    write_tensorpack_stream,
)

_PAYLOAD_OFFSET = 128
_PAYLOAD_OPEN_PASSES = 2
_FILE_HEADER_BYTE_COUNT = 32


def _budget(
    *,
    maximum_file_byte_count: int = 1 << 23,
    maximum_tensor_count: int = 32,
    maximum_total_payload_byte_count: int = 1 << 22,
) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=maximum_tensor_count,
        maximum_total_payload_byte_count=maximum_total_payload_byte_count,
    )


def _record(name: str, payload: bytes) -> TensorRecord:
    return TensorRecord(
        name=name,
        dtype=TensorDType.UINT8,
        shape=(len(payload),),
        payload=payload,
    )


class _ChunkedSource(BytesIO):
    def __init__(self, payload: bytes, *, chunk_byte_count: int = 97) -> None:
        super().__init__(payload)
        self.chunk_byte_count = chunk_byte_count
        self.requests: list[int] = []
        self.returned_byte_count = 0
        self.eof_read_count = 0

    def read(self, size: int | None = -1, /) -> bytes:
        self.requests.append(-1 if size is None else size)
        bounded_size = (
            self.chunk_byte_count if size is None or size < 0 else min(size, self.chunk_byte_count)
        )
        chunk = super().read(bounded_size)
        self.returned_byte_count += len(chunk)
        self.eof_read_count += not chunk
        return chunk

    def seek(self, pos: int, whence: int = 0, /) -> int:
        del pos, whence
        raise AssertionError("streaming TensorPack APIs must not seek")


class _PayloadFactory:
    def __init__(self, payloads: tuple[bytes, ...]) -> None:
        self.payloads = payloads
        self.open_count = 0
        self.sources: list[_ChunkedSource] = []

    def __call__(self) -> BinaryIO:
        payload = self.payloads[min(self.open_count, len(self.payloads) - 1)]
        self.open_count += 1
        source = _ChunkedSource(payload, chunk_byte_count=53)
        self.sources.append(source)
        return source


class _CaptureStage(BytesIO):
    def __init__(self, store: Callable[[bytes], None]) -> None:
        super().__init__()
        self._store = store

    def close(self) -> None:
        if not self.closed:
            self._store(self.getvalue())
        super().close()


class _MemoryStagedSink:
    def __init__(self, *, corrupt_reread: bool = False) -> None:
        self.corrupt_reread = corrupt_reread
        self.staged = b""
        self.published: bytes | None = None
        self.staging_open_count = 0
        self.reread_source: _ChunkedSource | None = None
        self.publish_count = 0
        self.abort_count = 0

    def _store(self, payload: bytes) -> None:
        self.staged = payload

    def open_staging(self) -> BinaryIO:
        self.staging_open_count += 1
        return _CaptureStage(self._store)

    def open_staged_source(self) -> BinaryIO:
        payload = bytearray(self.staged)
        if self.corrupt_reread and payload:
            payload[-1] ^= 1
        self.reread_source = _ChunkedSource(bytes(payload), chunk_byte_count=61)
        return self.reread_source

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        assert self.published is None
        assert self.reread_source is not None
        assert self.reread_source.returned_byte_count == len(self.staged)
        assert self.reread_source.eof_read_count == 1
        assert receipt.file_byte_count == len(self.staged)
        assert receipt.sha256 == hashlib.sha256(self.staged).hexdigest()
        self.published = self.staged
        self.publish_count += 1

    def abort(self) -> None:
        self.staged = b""
        self.abort_count += 1


def _record_source(name: str, factory: _PayloadFactory) -> TensorRecordSource:
    payload = factory.payloads[0]
    return TensorRecordSource(
        name=name,
        dtype=TensorDType.UINT8,
        shape=(len(payload),),
        payload_byte_count=len(payload),
        open_payload=factory,
    )


class WhenABoundedStreamIsRead:
    def should_decode_every_record_without_seeking(self) -> None:
        # Given: a complete pack arrives through short, non-seekable reads
        records = (_record("a", b"abc"), _record("b", b"defg"))
        payload = encode_tensorpack(records)
        source = _ChunkedSource(payload)

        # When: the public complete streaming reader authenticates and decodes it
        observed = read_tensorpack_stream(
            source,
            expected_file_byte_count=len(payload),
            expected_sha256=tensorpack_sha256(payload),
            resource_budget=_budget(),
        )

        # Then: all records are returned only after the exact extent and EOF are consumed
        assert observed == records
        assert source.returned_byte_count == len(payload)
        assert source.eof_read_count == 1
        assert max(source.requests) <= 1 << 16

    def should_hash_exactly_the_bounded_extent_without_retaining_it(self) -> None:
        # Given: a valid pack is exposed only through short reads
        payload = encode_tensorpack((_record("a", b"abc"),))
        source = _ChunkedSource(payload, chunk_byte_count=11)

        # When: the public streaming hash operation consumes the declared extent
        observed = hash_tensorpack_stream(
            source,
            expected_file_byte_count=len(payload),
            resource_budget=_budget(),
        )

        # Then: its identity covers every byte and an exact EOF probe
        assert observed == tensorpack_sha256(payload)
        assert source.returned_byte_count == len(payload)
        assert source.eof_read_count == 1


class WhenOneRecordIsSelectedFromAStream:
    def should_allocate_only_the_requested_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a tiny requested record precedes an unrelated two-MiB payload
        requested = _record("a", b"abc")
        unrelated = _record("z", bytes(2 << 20))
        payload = encode_tensorpack((requested, unrelated))
        source = _ChunkedSource(payload, chunk_byte_count=251)
        allocations: list[int] = []
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def tracked_bytearray(byte_count: int) -> bytearray:
            allocations.append(byte_count)
            return bytearray(byte_count)

        monkeypatch.setattr(bounded_io, "bytearray", tracked_bytearray, raising=False)

        # When: the named reader validates both records and retains only the requested one
        observed = read_tensorpack_record_from_stream(
            source,
            "a",
            expected_file_byte_count=len(payload),
            expected_sha256=tensorpack_sha256(payload),
            resource_budget=_budget(),
        )

        # Then: unrelated bytes are streamed through CRC/SHA but never retained
        assert observed == requested
        assert allocations == [len(requested.payload)]
        assert source.returned_byte_count == len(payload)
        assert source.eof_read_count == 1

    def should_reject_a_full_file_digest_change_in_an_unrelated_payload(self) -> None:
        # Given: both packs have valid CRCs but differ only in the unrequested payload
        requested = _record("a", b"a")
        original = encode_tensorpack((requested, _record("z", b"original")))
        changed = encode_tensorpack((requested, _record("z", b"changed!")))
        source = _ChunkedSource(changed)

        # When: the named read is bound to the original complete-file identity
        # Then: it consumes all changed bytes and rejects the unrelated SHA change
        with pytest.raises(TensorPackFormatError, match="SHA-256"):
            read_tensorpack_record_from_stream(
                source,
                "a",
                expected_file_byte_count=len(changed),
                expected_sha256=tensorpack_sha256(original),
                resource_budget=_budget(),
            )
        assert source.returned_byte_count == len(changed)
        assert source.eof_read_count == 1


class WhenAStreamExtentExceedsItsBound:
    def should_refuse_the_payload_budget_before_allocation_or_transfer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a record payload begins at offset 128 but no payload byte is budgeted
        payload = encode_tensorpack((_record("a", b"abc"),))
        source = _ChunkedSource(payload)
        allocations: list[int] = []
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def tracked_bytearray(byte_count: int) -> bytearray:
            allocations.append(byte_count)
            return bytearray(byte_count)

        monkeypatch.setattr(bounded_io, "bytearray", tracked_bytearray, raising=False)

        # When: the reader reaches the declared payload extent
        # Then: budget refusal precedes allocation and the first payload transfer
        with pytest.raises(TensorPackFormatError, match="total-payload resource budget"):
            read_tensorpack_stream(
                source,
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(maximum_total_payload_byte_count=0),
            )
        assert allocations == []
        assert source.returned_byte_count == _PAYLOAD_OFFSET

    def should_refuse_u64_offset_overflow_before_allocation_or_transfer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authenticated metadata declares a MAX_U64 payload after offset 128
        mutated = bytearray(encode_tensorpack((_record("a", b"abc"),)))
        maximum_u64 = (1 << 64) - 1
        struct.pack_into("<Q", mutated, 40, maximum_u64)
        struct.pack_into("<Q", mutated, 48, maximum_u64)
        struct.pack_into("<Q", mutated, 64, maximum_u64)
        payload = bytes(mutated)
        source = _ChunkedSource(payload)
        allocations: list[int] = []
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def tracked_bytearray(byte_count: int) -> bytearray:
            allocations.append(byte_count)
            return bytearray(byte_count)

        monkeypatch.setattr(bounded_io, "bytearray", tracked_bytearray, raising=False)

        # When: adding the payload extent would overflow the fixed-width file offset
        # Then: checked u64 arithmetic refuses before allocating or reading payload bytes
        with pytest.raises(TensorPackFormatError, match="payload extent overflows u64"):
            read_tensorpack_record_from_stream(
                source,
                "a",
                expected_file_byte_count=maximum_u64,
                expected_sha256=hashlib.sha256(payload).hexdigest(),
                resource_budget=_budget(
                    maximum_file_byte_count=maximum_u64,
                    maximum_total_payload_byte_count=maximum_u64,
                ),
            )
        assert allocations == []
        assert source.returned_byte_count == _PAYLOAD_OFFSET


class WhenCanonicalBytesArePublished:
    def should_refuse_a_file_budget_smaller_than_the_header_before_staging(self) -> None:
        # Given: even an empty canonical pack cannot fit its fixed file header
        sink = _MemoryStagedSink()

        # When: the writer preflights the complete empty-pack extent
        # Then: it refuses before opening private staging or attempting publication
        with pytest.raises(CanonicalReferenceError, match="writer file resource budget"):
            write_tensorpack_stream(
                sink,
                (),
                resource_budget=_budget(maximum_file_byte_count=_FILE_HEADER_BYTE_COUNT - 1),
            )
        assert sink.staging_open_count == 0
        assert sink.publish_count == 0

    def should_leave_a_fully_verified_stage_private_for_an_outer_transaction(self) -> None:
        # Given: an outer artifact transaction owns a private TensorPack destination
        factory = _PayloadFactory((b"abc",))
        sink = _MemoryStagedSink()

        # When: TensorPack emission stops after its mandatory independent reread
        receipt = stage_tensorpack_stream(
            sink,
            (_record_source("a", factory),),
            resource_budget=_budget(),
        )

        # Then: authenticated bytes remain private until the outer transaction acts
        expected = encode_tensorpack((_record("a", b"abc"),))
        assert sink.staged == expected
        assert sink.published is None
        assert sink.publish_count == 0
        assert sink.abort_count == 0
        assert receipt.file_byte_count == len(expected)
        assert receipt.sha256 == tensorpack_sha256(expected)
        assert sink.reread_source is not None
        assert sink.reread_source.eof_read_count == 1
        sink.abort()

    def should_reread_the_private_stage_before_create_once_publication(self) -> None:
        # Given: two bounded payloads can each be reopened for CRC and emission passes
        first_factory = _PayloadFactory((b"abc",))
        second_factory = _PayloadFactory((b"defg",))
        sources = (
            _record_source("b", second_factory),
            _record_source("a", first_factory),
        )
        sink = _MemoryStagedSink()

        # When: the staged streaming writer emits, rereads, and publishes
        receipt = write_tensorpack_stream(sink, sources, resource_budget=_budget())

        # Then: publication is canonical, authenticated, create-once, and last
        expected = encode_tensorpack((_record("a", b"abc"), _record("b", b"defg")))
        assert sink.published == expected
        assert sink.publish_count == 1
        assert sink.abort_count == 0
        assert receipt.file_byte_count == len(expected)
        assert receipt.sha256 == tensorpack_sha256(expected)
        assert first_factory.open_count == second_factory.open_count == _PAYLOAD_OPEN_PASSES
        assert all(source.closed for source in first_factory.sources + second_factory.sources)

    def should_abort_without_publication_when_the_staged_reread_is_corrupt(self) -> None:
        # Given: private staging mutates before its mandatory verification reread
        factory = _PayloadFactory((b"abc",))
        sink = _MemoryStagedSink(corrupt_reread=True)

        # When: the staged bytes no longer match their emitted CRC and SHA
        # Then: verification fails, the stage is aborted, and nothing is published
        with pytest.raises(TensorPackFormatError):
            write_tensorpack_stream(
                sink,
                (_record_source("a", factory),),
                resource_budget=_budget(),
            )
        assert sink.published is None
        assert sink.publish_count == 0
        assert sink.abort_count == 1

    def should_refuse_extent_budget_before_opening_payload_or_stage(self) -> None:
        # Given: declared payload metadata already exceeds the caller's file budget
        factory = _PayloadFactory((bytes(1024),))
        sink = _MemoryStagedSink()

        # When: the writer preflights checked canonical extents
        # Then: it refuses before source transfer, staging, or publication
        with pytest.raises(CanonicalReferenceError, match="writer file resource budget"):
            write_tensorpack_stream(
                sink,
                (_record_source("a", factory),),
                resource_budget=_budget(maximum_file_byte_count=128),
            )
        assert factory.open_count == 0
        assert sink.staging_open_count == 0
        assert sink.publish_count == 0
        assert sink.abort_count == 1


class WhenTheWholeBytesCompatibilityAdapterIsUsed:
    def should_expose_its_deliberate_tiny_file_cap(self) -> None:
        # Given: the retained whole-bytes facade is intentionally not the primary API
        # When: its public resource constant is examined
        # Then: callers can route larger artifacts to bounded streaming instead
        assert WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT == 1 << 24
