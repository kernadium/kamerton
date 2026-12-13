"""Adversarial state, allocation, and cleanup controls for TensorPack streaming."""

from collections.abc import Buffer, Callable
from io import BytesIO
from typing import BinaryIO

import pytest

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackFormatError,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    TensorRecordSource,
    encode_tensorpack,
    hash_tensorpack_stream,
    read_tensorpack_stream,
    read_tensorpack_to_staged_sink,
    stage_tensorpack_stream,
    tensorpack_sha256,
    write_tensorpack_stream,
)

_PAYLOAD_OFFSET = 128
_MUTATED_PAYLOAD_BUDGET = 4096
_MUTATED_SOURCE_BYTE_COUNT = 1000
_SOURCE_BOUND_PROBE_BYTE_COUNT = 2


def _budget(
    *,
    maximum_file_byte_count: int = 1 << 20,
    maximum_tensor_count: int = 32,
    maximum_total_payload_byte_count: int = 1 << 19,
) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=maximum_tensor_count,
        maximum_total_payload_byte_count=maximum_total_payload_byte_count,
    )


def _record(payload: bytes = b"abc") -> TensorRecord:
    return TensorRecord(name="a", dtype=TensorDType.UINT8, shape=(len(payload),), payload=payload)


def _source(payload: bytes = b"abc") -> TensorRecordSource:
    return TensorRecordSource(
        name="a",
        dtype=TensorDType.UINT8,
        shape=(len(payload),),
        payload_byte_count=len(payload),
        open_payload=lambda: BytesIO(payload),
    )


class _Cancellation(BaseException):
    pass


class _CountingSource(BytesIO):
    def __init__(self, payload: bytes, callback: Callable[[], None] | None = None) -> None:
        super().__init__(payload)
        self.callback = callback
        self.returned_byte_count = 0

    def read(self, size: int | None = -1, /) -> bytes:
        if self.callback is not None:
            callback, self.callback = self.callback, None
            callback()
        chunk = super().read(size)
        self.returned_byte_count += len(chunk)
        return chunk


class _CaptureStage(BytesIO):
    def __init__(self, store: Callable[[bytes], None]) -> None:
        super().__init__()
        self.store = store

    def close(self) -> None:
        if not self.closed:
            self.store(self.getvalue())
        super().close()


class _ReadFailureSource(BytesIO):
    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self.failure = failure

    def read(self, size: int | None = -1, /) -> bytes:
        del size
        raise self.failure

    def close(self) -> None:
        if self.closed:
            return
        super().close()
        raise RuntimeError("close cleanup")


class _StagedSink:
    def __init__(
        self,
        *,
        verify_failure: BaseException | None = None,
        publish_failure: BaseException | None = None,
        abort_failure: BaseException | None = None,
    ) -> None:
        self.verify_failure = verify_failure
        self.publish_failure = publish_failure
        self.abort_failure = abort_failure
        self.staged = b""
        self.published: bytes | None = None
        self.staging_open_count = 0
        self.publish_count = 0
        self.abort_count = 0

    def open_staging(self) -> BinaryIO:
        self.staging_open_count += 1
        return _CaptureStage(self._store)

    def _store(self, payload: bytes) -> None:
        self.staged = payload

    def open_staged_source(self) -> BinaryIO:
        if self.verify_failure is not None:
            return _ReadFailureSource(self.verify_failure)
        return BytesIO(self.staged)

    def publish_create_once(self, receipt: TensorPackWriteReceipt) -> None:
        del receipt
        self.publish_count += 1
        if self.publish_failure is not None:
            raise self.publish_failure
        self.published = self.staged

    def abort(self) -> None:
        self.abort_count += 1
        if self.abort_failure is not None:
            raise self.abort_failure
        self.staged = b""


class _FailingDestination(BytesIO):
    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self.failure = failure

    def write(self, payload: Buffer, /) -> int:
        del payload
        raise self.failure

    def close(self) -> None:
        if self.closed:
            return
        super().close()
        raise RuntimeError("close cleanup")


class _CloseFailureDestination(BytesIO):
    def __init__(self, failure: BaseException) -> None:
        super().__init__()
        self.failure = failure

    def close(self) -> None:
        if self.closed:
            return
        super().close()
        raise self.failure


class _RecordSink:
    def __init__(
        self,
        *,
        commit_failure: BaseException | None = None,
        destination_failure: BaseException | None = None,
        destination_close_failure: BaseException | None = None,
        abort_failure: BaseException | None = None,
    ) -> None:
        self.commit_failure = commit_failure
        self.destination_failure = destination_failure
        self.destination_close_failure = destination_close_failure
        self.abort_failure = abort_failure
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
        del name, dtype, shape, payload_byte_count
        if self.destination_failure is not None:
            return _FailingDestination(self.destination_failure)
        if self.destination_close_failure is not None:
            return _CloseFailureDestination(self.destination_close_failure)
        return BytesIO()

    def commit(self) -> None:
        self.commit_count += 1
        if self.commit_failure is not None:
            raise self.commit_failure

    def abort(self) -> None:
        self.abort_count += 1
        if self.abort_failure is not None:
            raise self.abort_failure


class WhenCleanupAlsoFails:
    def should_preserve_a_record_commit_failure_when_abort_raises(self) -> None:
        # Given: commit is the primary failure and abort also fails
        payload = encode_tensorpack((_record(),))
        primary = LookupError("commit primary")
        sink = _RecordSink(commit_failure=primary, abort_failure=RuntimeError("abort cleanup"))

        # When: full authentication succeeds but the caller cannot commit
        # Then: abort is attempted and its failure cannot replace the commit failure
        with pytest.raises(LookupError) as observed:
            read_tensorpack_to_staged_sink(
                BytesIO(payload),
                sink,
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(),
            )
        assert observed.value is primary
        assert sink.commit_count == sink.abort_count == 1

    def should_preserve_base_exception_during_destination_close_and_abort(self) -> None:
        # Given: payload transfer is cancelled and both close and abort also fail
        payload = encode_tensorpack((_record(),))
        primary = _Cancellation("transfer cancelled")
        sink = _RecordSink(
            destination_failure=primary,
            abort_failure=RuntimeError("abort cleanup"),
        )

        # When: the record destination rejects its first payload chunk
        # Then: cleanup runs, but the exact cancellation remains visible
        with pytest.raises(_Cancellation) as observed:
            read_tensorpack_to_staged_sink(
                BytesIO(payload),
                sink,
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=_budget(),
            )
        assert observed.value is primary
        assert sink.abort_count == 1

    def should_preserve_crc_rejection_when_close_and_abort_raise_base_exception(self) -> None:
        # Given: payload corruption changes SHA while close and abort both cancel
        original = encode_tensorpack((_record(),))
        corrupted = bytearray(original)
        corrupted[_PAYLOAD_OFFSET] ^= 1
        sink = _RecordSink(
            destination_close_failure=_Cancellation("close cleanup"),
            abort_failure=_Cancellation("abort cleanup"),
        )

        # When: the record-local CRC rejection begins both cleanup paths
        # Then: the specific rejection wins over SHA and both BaseException cleanups
        with pytest.raises(TensorPackFormatError, match="CRC-32"):
            read_tensorpack_to_staged_sink(
                BytesIO(bytes(corrupted)),
                sink,
                expected_file_byte_count=len(corrupted),
                expected_sha256=tensorpack_sha256(original),
                resource_budget=_budget(),
            )
        assert sink.commit_count == 0
        assert sink.abort_count == 1

    def should_preserve_base_exception_during_verification_close_and_abort(self) -> None:
        # Given: independent staged reread is cancelled and both cleanup paths fail
        primary = _Cancellation("verification cancelled")
        sink = _StagedSink(
            verify_failure=primary,
            abort_failure=RuntimeError("abort cleanup"),
        )

        # When: the verified-stage operation begins its independent reread
        # Then: close and abort are attempted without replacing the cancellation
        with pytest.raises(_Cancellation) as observed:
            stage_tensorpack_stream(sink, (_source(),), resource_budget=_budget())
        assert observed.value is primary
        assert sink.abort_count == 1

    def should_preserve_create_once_refusal_and_the_existing_publication(self) -> None:
        # Given: create-once publication refuses an existing target and abort also fails
        primary = FileExistsError("publication exists")
        sink = _StagedSink(
            publish_failure=primary,
            abort_failure=RuntimeError("abort cleanup"),
        )
        sink.published = b"existing"

        # When: verified private bytes reach the create-once boundary
        # Then: the refusal remains primary and the existing publication is unchanged
        with pytest.raises(FileExistsError) as observed:
            write_tensorpack_stream(sink, (_source(),), resource_budget=_budget())
        assert observed.value is primary
        assert sink.published == b"existing"
        assert sink.publish_count == sink.abort_count == 1


class WhenCallerOwnedLimitsMutate:
    def should_keep_the_entry_budget_snapshot_when_source_reads_mutate_the_caller(self) -> None:
        # Given: no payload is admitted, but the first source read widens the caller's budget
        payload = encode_tensorpack((_record(),))
        budget = _budget(maximum_total_payload_byte_count=0)
        source = _CountingSource(
            payload,
            lambda: object.__setattr__(
                budget,
                "maximum_total_payload_byte_count",
                _MUTATED_PAYLOAD_BUDGET,
            ),
        )

        # When: metadata is streamed after the operation-entry snapshot
        # Then: the original zero-payload bound still refuses before payload transfer
        with pytest.raises(TensorPackFormatError, match="total-payload resource budget"):
            read_tensorpack_stream(
                source,
                expected_file_byte_count=len(payload),
                expected_sha256=tensorpack_sha256(payload),
                resource_budget=budget,
            )
        assert budget.maximum_total_payload_byte_count == _MUTATED_PAYLOAD_BUDGET
        assert source.returned_byte_count == _PAYLOAD_OFFSET

    @pytest.mark.parametrize(
        ("field_name", "invalid_value"),
        (
            ("maximum_file_byte_count", -1),
            ("maximum_tensor_count", 1 << 32),
            ("maximum_total_payload_byte_count", 1 << 64),
        ),
        ids=("negative_file_cap", "oversized_tensor_cap", "oversized_payload_cap"),
    )
    def should_revalidate_every_budget_scalar_at_entry(
        self, field_name: str, invalid_value: int
    ) -> None:
        # Given: a once-valid frozen budget was reflectively changed after construction
        budget = _budget()
        object.__setattr__(budget, field_name, invalid_value)

        # When: a bounded operation snapshots its caller-owned limits
        # Then: reconstruction validates the changed scalar before any source read
        with pytest.raises(CanonicalReferenceError, match="resource budget limits"):
            hash_tensorpack_stream(BytesIO(), expected_file_byte_count=0, resource_budget=budget)

    def should_keep_source_metadata_snapshot_when_the_opener_mutates_the_caller(self) -> None:
        # Given: the first opener changes a declared one-byte source into a large source
        opened: list[_CountingSource] = []
        source_record: TensorRecordSource

        def open_payload() -> BinaryIO:
            object.__setattr__(source_record, "shape", (_MUTATED_SOURCE_BYTE_COUNT,))
            object.__setattr__(
                source_record,
                "payload_byte_count",
                _MUTATED_SOURCE_BYTE_COUNT,
            )
            stream = _CountingSource(bytes(_MUTATED_SOURCE_BYTE_COUNT))
            opened.append(stream)
            return stream

        source_record = TensorRecordSource(
            name="a",
            dtype=TensorDType.UINT8,
            shape=(1,),
            payload_byte_count=1,
            open_payload=open_payload,
        )
        sink = _StagedSink()

        # When: preflight opens the payload after capturing immutable metadata
        # Then: it enforces the admitted one-byte extent before opening private staging
        with pytest.raises(CanonicalReferenceError, match="exact byte bound"):
            stage_tensorpack_stream(sink, (source_record,), resource_budget=_budget())
        assert source_record.payload_byte_count == _MUTATED_SOURCE_BYTE_COUNT
        assert opened[0].returned_byte_count == _SOURCE_BOUND_PROBE_BYTE_COUNT
        assert sink.staging_open_count == 0
        assert sink.abort_count == 1
