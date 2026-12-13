"""Bounded and repeatable reset-slice source authentication proofs."""

import hashlib
import struct
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
from typing import Any, BinaryIO, cast

import numpy as np
import pytest

from kamerton_canonical.optimizer.neuron_reset import reset_material_stream as material_stream_core
from kamerton_canonical.optimizer.neuron_reset.reset_material_stream import decode_reset_fp32_source
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialError,
    OptimizerResetSliceMaterial,
    OptimizerResetTensorMaterial,
)
from tests.neuron_reset.test_optimizer_reset_request_authority import (
    _request,
    _result,
    _tensor_material,
)
from tests.optimizer_update.optimizer_bounded_source_support import BytesSource

_REQUIRED_PASS_COUNT = 2


class _ChunkedStream(BytesIO):
    def __init__(self, payload: bytes, chunk_byte_count: int) -> None:
        super().__init__(payload)
        self._chunk_byte_count = chunk_byte_count

    def read(self, size: int | None = -1) -> bytes:
        requested = -1 if size is None else size
        if requested < 0:
            requested = self._chunk_byte_count
        return super().read(min(requested, self._chunk_byte_count))

    def seekable(self) -> bool:
        return False

    def seek(self, offset: int, whence: int = 0) -> int:
        del offset, whence
        raise OSError("non-seekable")


class _PassSource:
    def __init__(
        self,
        passes: tuple[bytes, ...],
        *,
        byte_count: int,
        chunk_byte_count: int = 3,
    ) -> None:
        self._passes = passes
        self.byte_count = byte_count
        self.chunk_byte_count = chunk_byte_count
        self.open_count = 0
        self.closed = False

    def open_source(self) -> BinaryIO:
        payload = self._passes[min(self.open_count, len(self._passes) - 1)]
        self.open_count += 1
        return _ChunkedStream(payload, self.chunk_byte_count)

    def close(self) -> None:
        self.closed = True


class WhenResetSlicesCrossTheBoundedSourceSeam:
    def should_decode_unaligned_nonseekable_chunks_only_after_two_stable_passes(self) -> None:
        # Given: a stable fp32 payload exposed as unaligned non-seekable chunks
        payload = struct.pack("<3f", 1.25, -2.5, 0.0)
        source = _PassSource((payload, payload), byte_count=len(payload))

        # When: the bounded decoder authenticates and reopens the source
        decoded = decode_reset_fp32_source(
            source,
            expected_element_count=3,
            expected_sha256=hashlib.sha256(payload).hexdigest(),
        )

        # Then: it exposes the immutable values only after two stable passes
        assert np.array_equal(decoded, np.asarray((1.25, -2.5, 0.0), dtype=np.float32))
        assert not decoded.flags.writeable
        assert source.open_count == _REQUIRED_PASS_COUNT

    def should_refuse_when_the_reopened_payload_changes(self) -> None:
        # Given: two source passes with different payload bytes
        first = struct.pack("<2f", 1.0, 2.0)
        second = struct.pack("<2f", 1.0, 3.0)
        source = _PassSource((first, second), byte_count=len(first))

        # When: the decoder authenticates the reopened pass
        with pytest.raises(OptimizerResetMaterialError, match="SHA-256 mismatch"):
            decode_reset_fp32_source(
                source,
                expected_element_count=2,
                expected_sha256=hashlib.sha256(first).hexdigest(),
            )
        # Then: it refuses after exactly the required two passes
        assert source.open_count == _REQUIRED_PASS_COUNT

    def should_refuse_hidden_bytes_beyond_the_declared_extent(self) -> None:
        # Given: a source that hides one byte beyond its declared extent
        payload = struct.pack("<f", 1.0)
        source = _PassSource((payload + b"x",), byte_count=len(payload))

        # When: the decoder authenticates the declared source extent
        with pytest.raises(OptimizerResetMaterialError, match="exact byte extent"):
            decode_reset_fp32_source(
                source,
                expected_element_count=1,
                expected_sha256=hashlib.sha256(payload).hexdigest(),
            )
        # Then: it refuses on the first pass without reopening the source
        assert source.open_count == 1


class _EmptyReadStream(BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        del size
        return b""


class _EmptyReadSource:
    byte_count = 4

    def open_source(self) -> BinaryIO:
        return _EmptyReadStream()

    def close(self) -> None:
        pass


class WhenResetMaterialSourcesViolateTheirBoundedContract:
    def should_refuse_a_malformed_payload_digest(self) -> None:
        # Given: a payload source and a non-lowercase digest
        # When: two-pass decoding validates the digest syntax
        # Then: malformed authentication data refuses before opening a source
        with pytest.raises(OptimizerResetMaterialError, match="lowercase hexadecimal"):
            decode_reset_fp32_source(
                BytesSource(np.float32(1.0).tobytes()),
                expected_element_count=1,
                expected_sha256="F" * 64,
            )

    def should_refuse_a_source_that_makes_no_read_progress(self) -> None:
        # Given: a source declaring four bytes but returning an empty first chunk
        # When: the first authentication pass reads it
        # Then: exact-extent enforcement refuses without looping
        with pytest.raises(OptimizerResetMaterialError, match="exact byte extent"):
            decode_reset_fp32_source(
                _EmptyReadSource(),
                expected_element_count=1,
                expected_sha256="0" * 64,
            )

    def should_refuse_an_incomplete_binary32_payload_at_the_pass_leaf(self) -> None:
        # Given: a direct bounded pass whose exact extent is not a binary32 multiple
        payload = b"12345"
        # When: the leaf authenticator consumes its complete declared extent
        # Then: carry bytes are refused rather than discarded
        with pytest.raises(OptimizerResetMaterialError, match="not complete binary32"):
            material_stream_core._pass(
                BytesSource(payload),
                byte_count=len(payload),
                expected_sha256=hashlib.sha256(payload).hexdigest(),
                destination=None,
            )

    def should_refuse_a_foreign_source_before_reading(self) -> None:
        # Given: an object that does not implement the bounded source port
        # When: reset decoding authenticates its source boundary
        # Then: it refuses before byte-count or allocation work
        with pytest.raises(OptimizerResetMaterialError, match="must implement"):
            decode_reset_fp32_source(
                object(),
                expected_element_count=1,
                expected_sha256="0" * 64,
            )

    @pytest.mark.parametrize(
        "element_count",
        (
            pytest.param(0, id="zero"),
            pytest.param((1 << 64) // 4 + 1, id="above_u64"),
        ),
    )
    def should_refuse_an_element_count_outside_the_unsigned_u64_extent(
        self, element_count: int
    ) -> None:
        # Given: a bounded source and a nonpositive or overflowing element count
        # When: reset decoding derives its byte extent
        # Then: the guard refuses before allocating or opening the source
        with pytest.raises(OptimizerResetMaterialError, match="exceeds unsigned u64"):
            decode_reset_fp32_source(
                BytesSource(b""),
                expected_element_count=element_count,
                expected_sha256="0" * 64,
            )


class WhenResetMaterialCleanupDiscoverySeesPartialProviderObjects:
    def should_translate_a_missing_required_field(self) -> None:
        # Given: a partial provider object without the requested field
        # When: cleanup discovery asks for that mandatory member
        # Then: the incomplete record is translated to the reset boundary
        with pytest.raises(OptimizerResetMaterialError, match="must be complete"):
            material_stream_core._required_field(object(), "slices", "reset result")

    def should_register_one_cleanup_for_repeated_source_aliases(self) -> None:
        # Given: all three material fields aliasing one operation-lifetime source
        source = BytesSource(np.float32(1.0).tobytes())
        tensor = replace(_tensor_material(), little_endian_fp32_source=source)
        slice_material = OptimizerResetSliceMaterial(
            selection=_request().selections[0],
            up_projection_row=tensor,
            gate_projection_row=tensor,
            down_projection_column=tensor,
        )
        # When: cleanup discovery walks the complete slice
        cleanups = material_stream_core._reset_material_source_cleanups(_result((slice_material,)))
        # Then: identity deduplication retains exactly one close action
        assert len(cleanups) == 1

    @pytest.mark.parametrize(
        "source",
        (
            pytest.param(object(), id="missing_close"),
            pytest.param(SimpleNamespace(close=None), id="noncallable_close"),
        ),
    )
    def should_ignore_a_source_without_a_callable_cleanup(self, source: object) -> None:
        # Given: a discovered source without a callable close operation
        cleanups: list[object] = []
        # When: cleanup registration inspects it
        material_stream_core._register_source_cleanup(
            source,
            cast(Any, cleanups),
            set(),
        )
        # Then: no unsafe cleanup callback is retained
        assert cleanups == []

    def should_ignore_foreign_tensor_material_during_best_effort_discovery(self) -> None:
        # Given: an exact slice record whose material fields are foreign objects
        foreign = cast(OptimizerResetTensorMaterial, object())
        slice_material = OptimizerResetSliceMaterial(
            selection=_request().selections[0],
            up_projection_row=foreign,
            gate_projection_row=foreign,
            down_projection_column=foreign,
        )
        cleanups: list[Any] = []
        # When: best-effort cleanup discovery traverses the slice
        material_stream_core._register_slice_source_cleanups(slice_material, cleanups, set())
        # Then: it neither dereferences nor registers foreign material
        assert cleanups == []

    @pytest.mark.parametrize(
        "slices",
        (
            pytest.param(cast(tuple[OptimizerResetSliceMaterial, ...], []), id="foreign_inventory"),
            pytest.param((cast(OptimizerResetSliceMaterial, object()),), id="foreign_slice"),
        ),
    )
    def should_expose_no_cleanup_for_a_foreign_slice_inventory(
        self, slices: tuple[OptimizerResetSliceMaterial, ...]
    ) -> None:
        # Given: an exact result with a foreign inventory container or slice value
        result = replace(_result(), slices=slices)
        # When: cleanup discovery examines the result conservatively
        cleanups = material_stream_core._reset_material_source_cleanups(result)
        # Then: no foreign object is invoked as a cleanup
        assert cleanups == ()
