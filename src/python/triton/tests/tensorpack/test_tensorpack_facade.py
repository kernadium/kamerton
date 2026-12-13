"""Given/When/Then contracts for python_triton's shared canonical TensorPack facade."""

from __future__ import annotations

import hashlib
import io
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import NoReturn, overload

import pytest
from kamerton_canonical.tensorpack import (
    TensorPackFormatError as CanonicalTensorPackFormatError,
)
from kamerton_canonical.tensorpack import (
    TensorRecordExtent as CanonicalTensorRecordExtent,
)

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackErrorCode,
    TensorPackFormatError,
    TensorRecord,
    TensorRecordExtent,
    encode,
    hash_tensor_pack,
    read_record,
    read_tensor_pack,
    read_tensor_pack_inventory,
    write_tensor_pack,
)
from tests.tensorpack.tensorpack_refusal_test_support import BUDGET, RECORDS, refusal


class _Stream(io.RawIOBase):
    def __init__(self, answer: Callable[[int], object]) -> None:
        self._answer = answer

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> object:
        return self._answer(size)


class _MisreportedSequence(Sequence[TensorRecord]):
    def __init__(self, record: TensorRecord) -> None:
        self.record = record
        self.yielded_count = 0

    def __len__(self) -> int:
        return 1

    @overload
    def __getitem__(self, index: int) -> TensorRecord: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[TensorRecord]: ...

    def __getitem__(self, index: int | slice) -> TensorRecord | Sequence[TensorRecord]:
        if isinstance(index, slice):
            return (self.record,)[index]
        if index in (0, -1):
            return self.record
        raise IndexError(index)

    def __iter__(self) -> Iterator[TensorRecord]:
        for _ in range(10_000):
            self.yielded_count += 1
            yield self.record


def _failing_read(size: int) -> NoReturn:
    raise OSError(f"synthetic read failure at {size}")


class WhenTritonTensorPackDelegatesToCanonical:
    def should_alias_canonical_extent_and_subclass_canonical_format_error(self) -> None:
        # Given: the Triton TensorPack facade backed by kamerton_canonical.tensorpack
        # When: extent and refusal types are inspected
        # Then: extent is the canonical dataclass and refusal subclasses the canonical error
        assert TensorRecordExtent is CanonicalTensorRecordExtent
        assert issubclass(TensorPackFormatError, CanonicalTensorPackFormatError)

    def should_round_trip_all_eight_element_data_types_in_canonical_order(self) -> None:
        # Given: one record for every admitted ElementDataType supplied in reverse name order
        records = tuple(
            TensorRecord(f"t_{index:02d}", dtype, (1,), bytes(range(dtype.byte_count)))
            for index, dtype in reversed(list(enumerate(ElementDataType)))
        )

        # When: the facade encodes and decodes the complete pack
        encoded = encode(records, BUDGET)
        digest = hashlib.sha256(encoded).hexdigest()
        decoded = read_tensor_pack(encoded, digest, BUDGET)
        single = read_record(encoded, digest, "t_03", BUDGET)

        # Then: records return sorted in canonical ASCII order with bit-identical payloads
        assert decoded.records == tuple(sorted(records, key=lambda item: item.name))
        assert single == decoded.find("t_03")

    def should_publish_atomically_once_and_refuse_existing_destination(
        self, tmp_path: Path
    ) -> None:
        # Given: canonical records and a fresh destination file path
        destination = tmp_path / "weights.tpk"

        # When: the records are published once and then published again to the same path
        digest = write_tensor_pack(RECORDS, destination, BUDGET)
        duplicate_error = refusal(lambda: write_tensor_pack(RECORDS, destination, BUDGET))

        # Then: the first publication matches its SHA-256 and the second refuses overwrite
        payload = destination.read_bytes()
        assert digest == hashlib.sha256(payload).hexdigest()
        assert read_tensor_pack(payload, digest, BUDGET).records == RECORDS
        assert duplicate_error.code is TensorPackErrorCode.DESTINATION_ALREADY_EXISTS


class WhenTritonTensorPackInputsViolateBoundaries:
    def should_stop_after_one_extra_item_when_sequence_length_is_misreported(self) -> None:
        # Given: a sequence declaring length 1 whose iterator yields ten thousand items
        record = TensorRecord("value", ElementDataType.UINT8, (1,), b"x")
        sequence = _MisreportedSequence(record)

        # When: encode captures under a one-record budget
        error = refusal(lambda: encode(sequence, ResourceBudget(4096, 1, 1024)))

        # Then: capture stops at bounded lookahead without draining the iterator
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert sequence.yielded_count == 2

    def should_refuse_duplicate_names_and_missing_requested_records(self) -> None:
        # Given: duplicate names for encode and a valid pack missing a requested tensor
        encoded = encode(RECORDS, BUDGET)
        digest = hashlib.sha256(encoded).hexdigest()

        # When: duplicate encode and missing-name read_record execute
        dup_error = refusal(lambda: encode((RECORDS[0], RECORDS[0]), BUDGET))
        missing_error = refusal(lambda: read_record(encoded, digest, "absent.weight", BUDGET))

        # Then: each boundary returns its exact stable TensorPackErrorCode
        assert dup_error.code is TensorPackErrorCode.DUPLICATE_TENSOR_NAME
        assert missing_error.code is TensorPackErrorCode.REQUESTED_TENSOR_MISSING

    @pytest.mark.parametrize(
        ("answer", "expected_message"),
        (
            pytest.param(
                lambda _size: "text",
                "TensorPack source stream returned a non-bytes value",
                id="text",
            ),
            pytest.param(
                lambda size: b"\x00" * (size + 1),
                "TensorPack source stream exceeded its requested read bound",
                id="over-long-chunk",
            ),
            pytest.param(_failing_read, "TensorPack source read failed", id="os-error"),
        ),
    )
    def should_refuse_misbehaving_caller_streams_as_stream_io_failure(
        self, answer: Callable[[int], object], expected_message: str
    ) -> None:
        # Given: a caller stream returning invalid types, oversized chunks, or OSError
        source = _Stream(answer)

        # When: read_tensor_pack consumes the stream
        error = refusal(lambda: read_tensor_pack(source, "0" * 64, BUDGET))  # type: ignore[arg-type]  # negative control: raw stream double

        # Then: the stream error maps cleanly to STREAM_IO_FAILED
        assert (error.code, str(error)) == (TensorPackErrorCode.STREAM_IO_FAILED, expected_message)

    def should_refuse_oversized_buffers_and_streams_under_file_budget(self) -> None:
        # Given: a valid pack and a budget one byte smaller than the serialized payload
        payload = encode(RECORDS, BUDGET)
        digest = hashlib.sha256(payload).hexdigest()
        tight_budget = ResourceBudget(len(payload) - 1, 8, 1 << 15)

        # When: both buffer and stream sources exceed the file budget
        buf_error = refusal(lambda: read_tensor_pack(payload, digest, tight_budget))
        stream_error = refusal(lambda: read_tensor_pack(io.BytesIO(payload), digest, tight_budget))

        # Then: both fail closed with FILE_RESOURCE_BUDGET_EXCEEDED
        assert buf_error.code is TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED
        assert stream_error.code is TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED

    def should_refuse_tensor_count_and_total_payload_budgets_on_encode_and_read(self) -> None:
        # Given: a valid pack beside exact-fit, count-exceeded, and payload-exceeded budgets
        payload = encode(RECORDS, BUDGET)
        digest = hashlib.sha256(payload).hexdigest()
        total_payload = sum(len(record.payload) for record in RECORDS)
        exact_budget = ResourceBudget(len(payload), len(RECORDS), total_payload)
        count_budget = ResourceBudget(len(payload), len(RECORDS) - 1, total_payload)
        payload_budget = ResourceBudget(len(payload), len(RECORDS), total_payload - 1)

        # When: encode, read_tensor_pack, and inventory run under exact vs exceeded budgets
        assert encode(RECORDS, exact_budget) == payload
        assert read_tensor_pack(payload, digest, exact_budget).records == RECORDS
        assert len(read_tensor_pack_inventory(payload, digest, exact_budget)) == len(RECORDS)
        count_errors = (
            refusal(lambda: encode(RECORDS, count_budget)),
            refusal(lambda: read_tensor_pack(payload, digest, count_budget)),
            refusal(lambda: read_tensor_pack_inventory(payload, digest, count_budget)),
        )
        payload_errors = (
            refusal(lambda: encode(RECORDS, payload_budget)),
            refusal(lambda: read_tensor_pack(payload, digest, payload_budget)),
            refusal(lambda: read_tensor_pack_inventory(payload, digest, payload_budget)),
        )

        # Then: every entry point reports the exact resource-budget refusal code
        assert all(
            error.code is TensorPackErrorCode.TENSOR_COUNT_RESOURCE_BUDGET_EXCEEDED
            for error in count_errors
        )
        assert all(
            error.code is TensorPackErrorCode.PAYLOAD_RESOURCE_BUDGET_EXCEEDED
            for error in payload_errors
        )

    @pytest.mark.parametrize(
        ("limit_kind", "expected_code"),
        (
            pytest.param("file", TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED, id="file"),
            pytest.param(
                "count",
                TensorPackErrorCode.TENSOR_COUNT_RESOURCE_BUDGET_EXCEEDED,
                id="tensor-count",
            ),
            pytest.param(
                "payload",
                TensorPackErrorCode.PAYLOAD_RESOURCE_BUDGET_EXCEEDED,
                id="total-payload",
            ),
        ),
    )
    def should_refuse_write_tensor_pack_under_each_budget_ceiling_with_zero_residue(
        self,
        tmp_path: Path,
        limit_kind: str,
        expected_code: TensorPackErrorCode,
    ) -> None:
        # Given: an exact-fit baseline and one ceiling one unit below the serialized requirement
        payload = encode(RECORDS, BUDGET)
        total_payload = sum(len(record.payload) for record in RECORDS)
        budgets = {
            "file": ResourceBudget(len(payload) - 1, len(RECORDS), total_payload),
            "count": ResourceBudget(len(payload), len(RECORDS) - 1, total_payload),
            "payload": ResourceBudget(len(payload), len(RECORDS), total_payload - 1),
        }
        target_dir = tmp_path / limit_kind
        target_dir.mkdir()
        destination = target_dir / "weights.tpk"

        # When: write_tensor_pack runs under the exceeded budget ceiling
        error = refusal(lambda: write_tensor_pack(RECORDS, destination, budgets[limit_kind]))

        # Then: publication refuses with the exact code and leaves zero files or staging residue
        assert error.code is expected_code
        assert list(target_dir.iterdir()) == []

    def should_enforce_file_resource_budget_in_hash_tensor_pack(self) -> None:
        # Given: a valid pack stream beside exact-fit and one-byte-short file budgets
        payload = encode(RECORDS, BUDGET)
        expected_digest = hashlib.sha256(payload).hexdigest()
        exact_budget = ResourceBudget(len(payload), 8, 1 << 15)
        short_budget = ResourceBudget(len(payload) - 1, 8, 1 << 15)

        # When: hash_tensor_pack hashes under exact vs exceeded file ceilings
        observed_digest = hash_tensor_pack(
            io.BytesIO(payload),
            expected_file_byte_count=len(payload),
            resource_budget=exact_budget,
        )
        error = refusal(
            lambda: hash_tensor_pack(
                io.BytesIO(payload),
                expected_file_byte_count=len(payload),
                resource_budget=short_budget,
            )
        )

        # Then: exact budget returns the SHA-256 and exceeded budget fails closed
        assert observed_digest == expected_digest
        assert error.code is TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED
