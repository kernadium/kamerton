"""One-pass staged record extraction controls for TensorPack v1."""

import importlib
from collections.abc import Callable
from io import BytesIO
from typing import BinaryIO

import pytest

from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensorpack,
    read_tensorpack_to_staged_sink,
    tensorpack_sha256,
)

_PAYLOAD_OFFSET = 128
_TWO_RECORDS = 2


def _budget(*, payload_byte_count: int = 1 << 22) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=1 << 23,
        maximum_tensor_count=32,
        maximum_total_payload_byte_count=payload_byte_count,
    )


def _record(name: str, payload: bytes) -> TensorRecord:
    return TensorRecord(
        name=name,
        dtype=TensorDType.UINT8,
        shape=(len(payload),),
        payload=payload,
    )


class _ChunkedSource(BytesIO):
    def __init__(self, payload: bytes) -> None:
        super().__init__(payload)
        self.payload_byte_count = len(payload)
        self.returned_byte_count = 0
        self.eof_read_count = 0

    def read(self, size: int | None = -1, /) -> bytes:
        bounded_size = 79 if size is None or size < 0 else min(size, 79)
        chunk = super().read(bounded_size)
        self.returned_byte_count += len(chunk)
        self.eof_read_count += not chunk
        return chunk

    def seek(self, pos: int, whence: int = 0, /) -> int:
        del pos, whence
        raise AssertionError("staged record extraction must not seek")


class _CaptureRecord(BytesIO):
    def __init__(self, store: Callable[[bytes], None]) -> None:
        super().__init__()
        self._store = store

    def close(self) -> None:
        if not self.closed:
            self._store(self.getvalue())
        super().close()


class _RecordSink:
    def __init__(self, source: _ChunkedSource) -> None:
        self.source = source
        self.staged: dict[str, bytes] = {}
        self.published: dict[str, bytes] | None = None
        self.metadata: list[tuple[str, TensorDType, tuple[int, ...], int]] = []
        self.open_count = 0
        self.commit_count = 0
        self.abort_count = 0

    def open_record(
        self,
        *,
        name: str,
        dtype: TensorDType,
        shape: tuple[int, ...],
        payload_byte_count: int,
    ) -> BinaryIO:
        assert name not in self.staged
        self.open_count += 1
        self.metadata.append((name, dtype, shape, payload_byte_count))

        def store(payload: bytes) -> None:
            assert len(payload) == payload_byte_count
            self.staged[name] = payload

        return _CaptureRecord(store)

    def commit(self) -> None:
        assert self.source.returned_byte_count == self.source.payload_byte_count
        assert self.source.eof_read_count == 1
        self.published = dict(self.staged)
        self.commit_count += 1

    def abort(self) -> None:
        self.staged.clear()
        self.abort_count += 1


class WhenAllRecordsAreStreamedToPrivateStaging:
    def should_commit_only_after_full_authentication_without_codec_retention(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: two records include a large payload and a transactional caller sink
        records = (_record("a", b"abc"), _record("z", bytes(2 << 20)))
        payload = encode_tensorpack(records)
        source = _ChunkedSource(payload)
        sink = _RecordSink(source)
        allocations: list[int] = []
        bounded_io = importlib.import_module("kamerton_canonical.tensorpack._bounded_io")

        def tracked_bytearray(byte_count: int) -> bytearray:
            allocations.append(byte_count)
            return bytearray(byte_count)

        monkeypatch.setattr(bounded_io, "bytearray", tracked_bytearray, raising=False)

        # When: the one-pass all-record operation validates and stages the complete pack
        read_tensorpack_to_staged_sink(
            source,
            sink,
            expected_file_byte_count=len(payload),
            expected_sha256=tensorpack_sha256(payload),
            resource_budget=_budget(),
        )

        # Then: the codec retains no payload and commits the caller's exact private records last
        assert allocations == []
        assert sink.published == {record.name: record.payload for record in records}
        assert sink.metadata == [
            (record.name, record.dtype, record.shape, len(record.payload)) for record in records
        ]
        assert sink.open_count == len(records)
        assert sink.commit_count == 1
        assert sink.abort_count == 0

    def should_abort_every_staged_record_after_a_late_sha_failure(self) -> None:
        # Given: all payload CRCs are valid but an unrelated payload differs from expected identity
        requested = _record("a", b"abc")
        original = encode_tensorpack((requested, _record("z", b"original")))
        changed = encode_tensorpack((requested, _record("z", b"changed!")))
        source = _ChunkedSource(changed)
        sink = _RecordSink(source)

        # When: complete-file SHA validation fails after every record was staged
        # Then: no record becomes visible and all private bytes are aborted
        with pytest.raises(TensorPackFormatError, match="SHA-256"):
            read_tensorpack_to_staged_sink(
                source,
                sink,
                expected_file_byte_count=len(changed),
                expected_sha256=tensorpack_sha256(original),
                resource_budget=_budget(),
            )
        assert sink.open_count == _TWO_RECORDS
        assert sink.staged == {}
        assert sink.published is None
        assert sink.commit_count == 0
        assert sink.abort_count == 1
        assert source.returned_byte_count == len(changed)
        assert source.eof_read_count == 1

    def should_refuse_payload_budget_before_opening_record_storage(self) -> None:
        # Given: the first payload exceeds the caller's total-payload budget
        payload = encode_tensorpack((_record("a", b"abc"),))
        source = _ChunkedSource(payload)
        sink = _RecordSink(source)

        # When: metadata declares the excluded payload extent
        # Then: refusal precedes caller storage allocation and payload transfer
        with pytest.raises(TensorPackFormatError, match="total-payload resource budget"):
            read_tensorpack_to_staged_sink(
                source,
                sink,
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(payload_byte_count=0),
            )
        assert sink.open_count == 0
        assert sink.abort_count == 1
        assert source.returned_byte_count == _PAYLOAD_OFFSET
