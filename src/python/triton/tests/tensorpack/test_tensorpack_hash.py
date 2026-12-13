"""Given/When/Then discriminators for the TensorPack hash facade operation."""

from __future__ import annotations

import hashlib
import io

import pytest

from kamerton_triton.tensorpack import (
    ResourceBudget,
    TensorPackErrorCode,
    hash_tensor_pack,
)
from tests.tensorpack import foundation_tensorpack_wire_test_support as wire_support


def _budget(file_byte_count: int) -> ResourceBudget:
    return ResourceBudget(file_byte_count, 0, 0)


class _TrackingSource(io.BytesIO):
    def __init__(self, value: bytes, *, fragment_byte_count: int = 7) -> None:
        super().__init__(value)
        self.fragment_byte_count = fragment_byte_count
        self.maximum_requested_byte_count = 0
        self.read_count = 0

    def read(self, size: int | None = -1, /) -> bytes:
        requested = -1 if size is None else size
        self.maximum_requested_byte_count = max(self.maximum_requested_byte_count, requested)
        self.read_count += 1
        return super().read(min(requested, self.fragment_byte_count))


class _FailingSource(_TrackingSource):
    def read(self, size: int | None = -1, /) -> bytes:
        if self.read_count == 1:
            raise OSError("simulated source failure")
        return super().read(size)


class _AllocationFailingSource(_TrackingSource):
    def read(self, size: int | None = -1, /) -> bytes:
        del size
        raise MemoryError


class WhenTensorPackHashConsumesAnExactStream:
    def should_return_complete_identity_when_short_reads_reach_exact_eof(self) -> None:
        # Given: a borrowed non-seekable-style source that fragments every bounded read
        payload = bytes(range(251)) * 1021
        source = _TrackingSource(payload)

        # When: the owning TensorPack facade hashes the declared exact extent
        observed = hash_tensor_pack(
            source,
            expected_file_byte_count=len(payload),
            resource_budget=_budget(len(payload)),
        )

        # Then: every byte and the EOF probe contribute to one exact lowercase identity
        assert observed == hashlib.sha256(payload).hexdigest()
        assert source.maximum_requested_byte_count <= 1 << 16
        assert source.read_count > 1
        assert not source.closed

    def should_change_identity_when_one_authenticated_extent_byte_is_corrupted(self) -> None:
        # Given: two exact extents differing by one bit at one byte
        original = b"authenticated tensorpack extent"
        corrupted = bytearray(original)
        corrupted[7] ^= 1

        # When: each complete extent is independently hashed
        original_digest = hash_tensor_pack(
            io.BytesIO(original),
            expected_file_byte_count=len(original),
            resource_budget=_budget(len(original)),
        )
        corrupted_digest = hash_tensor_pack(
            io.BytesIO(corrupted),
            expected_file_byte_count=len(corrupted),
            resource_budget=_budget(len(corrupted)),
        )

        # Then: corruption cannot retain the authenticated artifact identity
        assert original_digest != corrupted_digest

    @pytest.mark.parametrize(
        ("declared_delta", "expected_message"),
        (
            pytest.param(1, "truncated", id="truncated-source"),
            pytest.param(-1, "trailing bytes", id="physical-trailing-byte"),
        ),
    )
    def should_refuse_without_digest_when_declared_extent_differs_from_physical_source(
        self,
        declared_delta: int,
        expected_message: str,
    ) -> None:
        # Given: an eight-byte borrowed source and a mismatching declared exact extent
        source = _TrackingSource(b"12345678", fragment_byte_count=3)
        declared_byte_count = 8 + declared_delta

        # When: hashing reaches truncation or the mandatory EOF probe
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=declared_byte_count,
                resource_budget=_budget(declared_byte_count),
            )
        )

        # Then: extent mismatch is a typed format refusal and the borrowed source stays open
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert expected_message in str(error)
        assert not source.closed


class WhenTensorPackHashPreconditionsRefuse:
    def should_refuse_file_budget_before_source_read_when_declared_extent_is_too_large(
        self,
    ) -> None:
        # Given: a source whose declared extent exceeds the caller's immutable entry budget
        source = _TrackingSource(b"12345678")

        # When: hash preflight compares the exact extent with the budget
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=8,
                resource_budget=_budget(7),
            )
        )

        # Then: resource refusal precedes every read and no source lifetime is consumed
        assert error.code is TensorPackErrorCode.FILE_RESOURCE_BUDGET_EXCEEDED
        assert source.read_count == 0
        assert not source.closed

    @pytest.mark.parametrize(
        "invalid_byte_count",
        (
            pytest.param(-1, id="negative"),
            pytest.param(True, id="boolean"),
            pytest.param(1 << 64, id="above-u64"),
        ),
    )
    def should_refuse_before_source_read_when_declared_extent_is_not_unsigned_64(
        self,
        invalid_byte_count: int,
    ) -> None:
        # Given: an untouched borrowed source and a noncanonical extent value
        source = _TrackingSource(b"")

        # When: hash preflight validates the declared exact extent
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=invalid_byte_count,
                resource_budget=_budget(0),
            )
        )

        # Then: unsigned-domain refusal occurs before reads and leaves source ownership unchanged
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert source.read_count == 0
        assert not source.closed

    def should_keep_entry_budget_snapshot_when_source_mutates_caller_owned_limits(self) -> None:
        # Given: a valid entry budget and a first-read hook that reflectively shrinks the caller
        payload = b"snapshot"
        budget = _budget(len(payload))

        class MutatingSource(_TrackingSource):
            def read(self, size: int | None = -1, /) -> bytes:
                object.__setattr__(budget, "maximum_file_bytes", 0)
                return super().read(size)

        source = MutatingSource(payload)

        # When: hashing runs from the operation-entry budget snapshot
        observed = hash_tensor_pack(
            source,
            expected_file_byte_count=len(payload),
            resource_budget=budget,
        )

        # Then: caller mutation cannot alter admitted bounds during the operation
        assert observed == hashlib.sha256(payload).hexdigest()
        assert budget.maximum_file_bytes == 0
        assert not source.closed

    def should_revalidate_caller_budget_when_frozen_value_was_reflectively_changed(self) -> None:
        # Given: a once-valid resource budget changed outside its unsigned domain
        budget = _budget(0)
        object.__setattr__(budget, "maximum_file_bytes", -1)
        source = _TrackingSource(b"")

        # When: the operation snapshots all caller-owned limits at entry
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=0,
                resource_budget=budget,
            )
        )

        # Then: reconstruction refuses before even the exact-EOF probe
        assert error.code is TensorPackErrorCode.INVALID_FORMAT
        assert source.read_count == 0
        assert not source.closed


class WhenTensorPackHashSourceFails:
    def should_map_stream_failure_without_closing_the_borrowed_source(self) -> None:
        # Given: a source that fails after returning its first bounded fragment
        source = _FailingSource(b"12345678", fragment_byte_count=3)

        # When: the exact-extent hash encounters the source I/O failure
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=8,
                resource_budget=_budget(8),
            )
        )

        # Then: a typed I/O refusal is primary and borrowed-source cleanup is not attempted
        assert error.code is TensorPackErrorCode.STREAM_IO_FAILED
        assert isinstance(error.__cause__, OSError)
        assert not source.closed

    def should_map_read_allocation_failure_without_closing_the_borrowed_source(self) -> None:
        # Given: a borrowed source whose bounded read cannot allocate its return bytes
        source = _AllocationFailingSource(b"x")

        # When: exact-extent hashing reaches the failing read
        error = wire_support.capture_format_error(
            lambda: hash_tensor_pack(
                source,
                expected_file_byte_count=1,
                resource_budget=_budget(1),
            )
        )

        # Then: allocation has its hash-specific identity and source ownership remains with caller
        assert error.code is TensorPackErrorCode.HASH_BUFFER_ALLOCATION_FAILED
        assert isinstance(error.__cause__, MemoryError)
        assert not source.closed
