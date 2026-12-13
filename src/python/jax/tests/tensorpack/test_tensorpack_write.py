"""Given/When/Then coverage for python_jax's shared TensorPack write operation."""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO

import pytest
from kamerton_canonical.tensorpack import (
    TensorPackStagedSink as SharedTensorPackStagedSink,
)
from kamerton_canonical.tensorpack import (
    TensorPackWriteReceipt as SharedTensorPackWriteReceipt,
)
from kamerton_canonical.tensorpack import (
    TensorRecordSource as SharedTensorRecordSource,
)
from kamerton_canonical.tensorpack import (
    write_tensorpack_stream as shared_write_tensorpack_stream,
)
from kamerton_python_test_support.tensorpack import MemoryStagedSink

from kamerton_jax import tensorpack
from kamerton_jax.tensorpack import (
    CanonicalReferenceError,
    TensorDType,
    TensorPackResourceBudget,
    TensorPackStagedSink,
    TensorPackWriteReceipt,
    TensorRecordSource,
    write_tensor_pack,
)

_WIRE_KAT = bytes.fromhex(
    "6b616d6572746f6e5f74706b0000000001000000010000004000000000000000"
    "010005010000000003000000000000000300000000000000de0758cb00000000"
    "0300000000000000610000000000000000000000000000000000000000000000"
    "0000000000000000000000000000000000000000000000000000000000000000"
    "0001ff"
)
_WIRE_KAT_SHA256 = "24ab18829dbc0cdfb3f34ccf135909da6063de79dcffa454bc6428fddfaf6c01"


def _budget(*, maximum_file_byte_count: int = 1 << 20) -> TensorPackResourceBudget:
    return TensorPackResourceBudget(
        maximum_file_byte_count=maximum_file_byte_count,
        maximum_tensor_count=64,
        maximum_total_payload_byte_count=1 << 18,
    )


class _PayloadFactory:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.open_count = 0

    def __call__(self) -> BinaryIO:
        self.open_count += 1
        return BytesIO(self.payload)


def _source(factory: _PayloadFactory) -> TensorRecordSource:
    return TensorRecordSource(
        name="a",
        dtype=TensorDType.UINT8,
        shape=(len(factory.payload),),
        payload_byte_count=len(factory.payload),
        open_payload=factory,
    )


class WhenTheTensorPackWriteFacadeIsObserved:
    def should_expose_the_shared_writer_when_the_facade_is_imported(self) -> None:
        # Given: the newly completed backend-free python_jax TensorPack write operation

        # When: its callable and supporting boundary types are inspected
        exposed = tuple(tensorpack.__all__)

        # Then: every new surface is the existing shared Python-family object
        assert write_tensor_pack is shared_write_tensorpack_stream
        assert TensorPackStagedSink is SharedTensorPackStagedSink
        assert TensorPackWriteReceipt is SharedTensorPackWriteReceipt
        assert TensorRecordSource is SharedTensorRecordSource
        assert "write_tensor_pack" in exposed


class WhenCanonicalTensorPackBytesAreWritten:
    def should_verify_then_create_once_publish_the_frozen_wire_bytes(self) -> None:
        # Given: one reopenable immutable payload and one empty caller-owned stage
        factory = _PayloadFactory(b"\x00\x01\xff")
        sink = MemoryStagedSink()

        # When: python_jax delegates emission, private reread, and publication to the shared writer
        receipt = write_tensor_pack(sink, (_source(factory),), resource_budget=_budget())

        # Then: exact canonical bytes are published only after both payload passes
        assert sink.published == _WIRE_KAT
        assert sink.publish_count == 1
        assert sink.abort_count == 0
        assert factory.open_count == 2
        assert receipt == TensorPackWriteReceipt(
            file_byte_count=len(_WIRE_KAT),
            sha256=_WIRE_KAT_SHA256,
        )

    def should_abort_private_bytes_when_create_once_publication_refuses(self) -> None:
        # Given: a valid private write whose external destination is already populated
        factory = _PayloadFactory(b"\x00\x01\xff")
        sink = MemoryStagedSink(reject_publication=True)

        # When: the caller-owned create-once boundary refuses publication
        with pytest.raises(RuntimeError, match="already populated"):
            write_tensor_pack(sink, (_source(factory),), resource_budget=_budget())

        # Then: the primary refusal survives and all unpublished staging is discarded
        assert sink.published is None
        assert sink.publish_count == 0
        assert sink.abort_count == 1
        assert sink.captured == []

    def should_refuse_extent_budget_before_opening_payload_or_staging(self) -> None:
        # Given: valid record metadata paired with a budget smaller than its canonical extent
        factory = _PayloadFactory(b"\x00\x01\xff")
        sink = MemoryStagedSink()

        # When: the shared writer preflights the complete bounded extent
        with pytest.raises(CanonicalReferenceError, match="writer file resource budget"):
            write_tensor_pack(
                sink,
                (_source(factory),),
                resource_budget=_budget(maximum_file_byte_count=130),
            )

        # Then: no payload, stage, or publication is opened before private-state cleanup
        assert factory.open_count == 0
        assert sink.staging_open_count == 0
        assert sink.publish_count == 0
        assert sink.abort_count == 1
