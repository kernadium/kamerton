"""Focused semantic-corruption refusal proofs for persisted optimizer state."""

from contextlib import closing
from copy import replace
from typing import cast

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import (
    OptimizerParameterPlan,
    OptimizerParameterSpec,
    optimizer_parameter_specifications,
)
from kamerton_canonical.optimizer.state_persistence import state_record_stream as record_stream_core
from kamerton_canonical.optimizer.state_persistence import (
    state_resource_budget as resource_budget_core,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import OptimizerStateAndLedger
from kamerton_canonical.optimizer.state_persistence.state_record_stream import (
    OptimizerStateStagedRecordSink,
    optimizer_state_record_sources,
)
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    decode_tensorpack,
    tensorpack_sha256,
)
from tests.optimizer_state.optimizer_state_codec_support import (
    candidate,
    graph,
    optimizer,
    parameters,
)
from tests.optimizer_state.optimizer_state_codec_support import dumped as _dump
from tests.optimizer_state.optimizer_state_codec_support import loaded as _load
from tests.optimizer_state.optimizer_state_codec_support import (
    with_state_records as _with_state_records,
)

_BINARY32_BYTE_COUNT = 4


class WhenContainedStateSemanticsAreMalformed:
    def should_refuse_a_nonfinite_adamw_moment(self) -> None:
        # Given: an authenticated TensorPack with one nonfinite fp32 moment
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        records = list(
            decode_tensorpack(
                payloads.state_tensorpack_bytes,
                expected_sha256=tensorpack_sha256(payloads.state_tensorpack_bytes),
                resource_budget=optimizer_state_resource_budget(
                    plan_parameter_shapes(graph), "adamw32"
                ),
            )
        )
        record_number = next(
            number for number, record in enumerate(records) if record.name.endswith(".first_moment")
        )
        payload = bytearray(records[record_number].payload)
        payload[:4] = np.asarray(np.nan, dtype="<f4").tobytes()
        records[record_number] = replace(records[record_number], payload=bytes(payload))

        # When: load decodes the fully authenticated semantic inventory
        # Then: nonfinite state refuses before a candidate is returned
        with pytest.raises(ValueError, match="non-finite"):
            _load(
                _with_state_records(payloads, tuple(records)),
                graph,
                optimizer,
                parameters,
            )

    def should_refuse_a_malformed_q8_zero_block(self) -> None:
        # Given: authenticated hybrid records with a noncanonical signed zero-block code
        graph, optimizer, parameters, _, payloads = _dump("hybrid_blockwise_adamw8bit")
        records = list(
            decode_tensorpack(
                payloads.state_tensorpack_bytes,
                expected_sha256=tensorpack_sha256(payloads.state_tensorpack_bytes),
                resource_budget=optimizer_state_resource_budget(
                    plan_parameter_shapes(graph), "hybrid_blockwise_adamw8bit"
                ),
            )
        )
        record_number = next(
            number
            for number, record in enumerate(records)
            if record.name.endswith(".first_moment.moment_code")
        )
        payload = bytearray(records[record_number].payload)
        payload[0] = 0
        records[record_number] = replace(records[record_number], payload=bytes(payload))

        # When: load reconstructs the q8 state after complete-file authentication
        # Then: codec canonicality refuses the whole operation candidate
        with pytest.raises(ValueError, match="zero-scale block"):
            _load(
                _with_state_records(payloads, tuple(records)),
                graph,
                optimizer,
                parameters,
            )


def _state_context() -> tuple[
    OptimizerParameterPlan,
    OptimizerStateAndLedger,
    ModelConfiguration,
    OptimizerConfiguration,
    dict[str, FloatTensor],
]:
    model = graph("adamw32")
    optimizer_configuration = optimizer("adamw32")
    registry = parameters(model)
    return (
        plan_parameter_shapes(model),
        candidate(model, optimizer_configuration, registry),
        model,
        optimizer_configuration,
        registry,
    )


def _committed_sink() -> OptimizerStateStagedRecordSink:
    parameter_plan, state_candidate, *_ = _state_context()
    sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
    sources = optimizer_state_record_sources(parameter_plan, state_candidate.optimizer_state)
    for source in sorted(sources, key=lambda item: item.name.encode("utf-8")):
        destination = sink.open_record(
            name=source.name,
            dtype=source.dtype,
            shape=source.shape,
            payload_byte_count=source.payload_byte_count,
        )
        with closing(source.open_payload()) as payload:
            while chunk := payload.read(7):
                assert destination.write(chunk) == len(chunk)
        destination.close()
    sink.commit()
    return sink


class WhenStateRecordDtypesCrossTheClosedRegistry:
    @pytest.mark.parametrize(
        "mapping",
        (
            pytest.param("host", id="host-mapping"),
            pytest.param("wire", id="wire-mapping"),
        ),
    )
    def should_refuse_an_unknown_dtype_mapping(self, mapping: str) -> None:
        # Given: a foreign value outside the closed TensorPack dtype enum
        foreign_dtype = cast(TensorDType, object())

        # When: one optimizer-state dtype mapping resolves it
        # Then: the mapping cannot silently select a representation
        with pytest.raises(CanonicalReferenceError, match="unsupported optimizer-state"):
            if mapping == "host":
                record_stream_core._numpy_dtype(foreign_dtype)
            else:
                record_stream_core._wire_dtype(foreign_dtype)

    @pytest.mark.parametrize(
        "array",
        (
            pytest.param(np.asarray((1.0,), dtype=np.float64), id="wrong_dtype"),
            pytest.param(np.zeros((2, 2), dtype=np.float32)[:, 0], id="noncontiguous"),
        ),
    )
    def should_refuse_noncanonical_array_storage(self, array: np.ndarray) -> None:
        # Given: an array whose dtype or contiguity violates the declared wire record
        # When: a bounded optimizer-state source is constructed
        # Then: the source refuses before exposing any byte
        with pytest.raises(CanonicalReferenceError, match="contiguous canonical data"):
            record_stream_core._ArraySource(array, TensorDType.FP32)


class WhenArrayBackedStateStreamsReceiveInvalidOperations:
    def should_refuse_reads_after_source_close(self) -> None:
        # Given: a closed optimizer-state source
        source = record_stream_core._ArraySource(
            np.asarray((1.0,), dtype=np.float32), TensorDType.FP32
        )
        source.close()
        # When: a caller requests another byte
        # Then: the source preserves ordinary closed-stream semantics
        with pytest.raises(ValueError, match="closed optimizer-state source"):
            source.read(1)

    def should_refuse_a_noninteger_read_extent(self) -> None:
        # Given: an open canonical optimizer-state source
        source = record_stream_core._ArraySource(
            np.asarray((1.0,), dtype=np.float32), TensorDType.FP32
        )
        # When: a foreign read-size type crosses the stream boundary
        # Then: it is rejected instead of being coerced
        with pytest.raises(TypeError, match="read size must be an integer"):
            source.read(cast(int, "1"))

    def should_refuse_writes_after_destination_close(self) -> None:
        # Given: a fully written and closed one-element destination
        destination = record_stream_core._ArrayDestination(
            np.empty(1, dtype=np.float32), TensorDType.FP32
        )
        assert destination.write(np.float32(1.0).tobytes()) == _BINARY32_BYTE_COUNT
        destination.close()
        # When: another payload is offered
        # Then: the destination refuses the post-close mutation
        with pytest.raises(ValueError, match="closed optimizer-state destination"):
            destination.write(b"")

    def should_refuse_a_chunk_above_the_constant_memory_bound(self) -> None:
        # Given: a destination large enough to distinguish chunk and extent guards
        destination = record_stream_core._ArrayDestination(
            np.empty(20_000, dtype=np.float32), TensorDType.FP32
        )
        # When: one write exceeds the fixed streaming chunk bound
        # Then: the chunk guard refuses it before any decode
        with pytest.raises(CanonicalReferenceError, match="chunk exceeds"):
            destination.write(bytes((1 << 16) + 1))

    def should_refuse_bytes_beyond_the_declared_destination_extent(self) -> None:
        # Given: a one-element destination with a four-byte authenticated extent
        destination = record_stream_core._ArrayDestination(
            np.empty(1, dtype=np.float32), TensorDType.FP32
        )
        # When: five bytes are offered within the per-call chunk bound
        # Then: the record extent guard refuses them atomically
        with pytest.raises(CanonicalReferenceError, match="exceeds its declared extent"):
            destination.write(b"12345")

    def should_reassemble_unaligned_writes(self) -> None:
        # Given: one binary32 value split before the first complete element
        destination = record_stream_core._ArrayDestination(
            np.empty(1, dtype=np.float32), TensorDType.FP32
        )
        payload = np.float32(1.25).tobytes()
        # When: the destination receives one byte and then the remaining bytes
        assert destination.write(payload[:1]) == 1
        assert destination.write(payload[1:]) == _BINARY32_BYTE_COUNT - 1
        destination.close()

        # Then: carry handling reconstructs the value
        assert destination.value.tolist() == [1.25]

    def should_allow_idempotent_close(self) -> None:
        # Given: one complete and already-closed binary32 destination
        destination = record_stream_core._ArrayDestination(
            np.empty(1, dtype=np.float32), TensorDType.FP32
        )
        payload = np.float32(1.25).tobytes()
        assert destination.write(payload) == _BINARY32_BYTE_COUNT
        destination.close()

        # When: close is requested again
        destination.close()

        # Then: the decoded value remains unchanged
        assert destination.value.tolist() == [1.25]

    def should_refuse_an_incomplete_destination_on_close(self) -> None:
        # Given: a destination containing only one byte of a binary32 element
        destination = record_stream_core._ArrayDestination(
            np.ones(1, dtype=np.float32), TensorDType.FP32
        )
        assert destination.write(b"\x01") == 1
        # When: the incomplete record is closed
        # Then: no partially decoded state is accepted
        with pytest.raises(CanonicalReferenceError, match="ended before"):
            destination.close()


class WhenAStagedStateSinkIsNotInACommittableState:
    def should_refuse_record_opening_after_abort(self) -> None:
        # Given: an aborted state sink and the first expected record contract
        parameter_plan, state_candidate, *_ = _state_context()
        source = optimizer_state_record_sources(parameter_plan, state_candidate.optimizer_state)[0]
        sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
        sink.abort()
        # When: a caller attempts to reopen staging
        # Then: the closed transaction refuses the write
        with pytest.raises(CanonicalReferenceError, match="no longer writable"):
            sink.open_record(
                name=source.name,
                dtype=source.dtype,
                shape=source.shape,
                payload_byte_count=source.payload_byte_count,
            )

    def should_refuse_an_unexpected_first_record(self) -> None:
        # Given: a fresh sink and a record that violates its sorted inventory
        parameter_plan, *_ = _state_context()
        sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
        # When: the first name does not match the next expected record
        # Then: no array becomes visible in the staged candidate
        with pytest.raises(CanonicalReferenceError, match="inventory is incomplete"):
            sink.open_record(
                name="foreign.state",
                dtype=TensorDType.FP32,
                shape=(1,),
                payload_byte_count=4,
            )

    def should_refuse_commit_before_the_complete_inventory_is_closed(self) -> None:
        # Given: a fresh sink with no authenticated records
        parameter_plan, *_ = _state_context()
        sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
        # When: commit is attempted before inventory completion
        # Then: the sink refuses to publish partial state
        with pytest.raises(CanonicalReferenceError, match="inventory is incomplete"):
            sink.commit()

    def should_refuse_a_second_commit(self) -> None:
        # Given: a completely authenticated and committed state sink
        sink = _committed_sink()
        # When: commit is requested again
        # Then: the transaction cannot be replayed
        with pytest.raises(CanonicalReferenceError, match="cannot commit twice"):
            sink.commit()

    def should_make_abort_idempotent(self) -> None:
        # Given: a fresh state sink
        parameter_plan, *_ = _state_context()
        sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
        # When: callers abort the same transaction twice
        sink.abort()
        sink.abort()
        # Then: it remains closed and exposes no candidate
        with pytest.raises(CanonicalReferenceError, match="not committed"):
            sink.optimizer_state("a" * 64)

    def should_refuse_state_access_before_commit(self) -> None:
        # Given: a fresh uncommitted state sink
        parameter_plan, *_ = _state_context()
        sink = OptimizerStateStagedRecordSink(parameter_plan, "adamw32")
        # When: semantic state is requested before authentication completes
        # Then: no partially initialized arrays escape
        with pytest.raises(CanonicalReferenceError, match="not committed"):
            sink.optimizer_state("a" * 64)


class WhenOptimizerStateResourceLimitsAreCrossed:
    def should_refuse_a_malformed_graph_inventory(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a forged descriptor inventory whose count cannot encode GRAPH-001
        parameter_plan, *_ = _state_context()
        specifications = tuple(optimizer_parameter_specifications(parameter_plan))[:6]

        def malformed_specifications(
            _parameter_plan: OptimizerParameterPlan,
        ) -> tuple[OptimizerParameterSpec, ...]:
            return specifications

        monkeypatch.setattr(
            resource_budget_core,
            "optimizer_parameter_specifications",
            malformed_specifications,
        )
        # When: the constant-memory budget derives the layout
        # Then: invalid graph arithmetic refuses before indexing fixed entries
        with pytest.raises(CanonicalReferenceError, match="invalid GRAPH-001 inventory"):
            resource_budget_core._resource_layout(parameter_plan, "adamw32")

    @pytest.mark.parametrize(
        ("limit_name", "message"),
        (
            pytest.param("_UINT32_MAXIMUM", "tensor count exceeds uint32", id="tensor_count"),
            pytest.param("_UINT64_MAXIMUM", "size exceeds uint64", id="byte_extent"),
        ),
    )
    def should_refuse_a_derived_budget_above_its_wire_integer_limit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        limit_name: str,
        message: str,
    ) -> None:
        # Given: a valid plan and a narrowed representative wire-integer limit
        parameter_plan, *_ = _state_context()
        monkeypatch.setattr(resource_budget_core, limit_name, 0)
        # When: the exact resource budget crosses that limit
        # Then: the corresponding wire-width guard refuses it
        with pytest.raises(CanonicalReferenceError, match=message):
            optimizer_state_resource_budget(parameter_plan, "adamw32")
