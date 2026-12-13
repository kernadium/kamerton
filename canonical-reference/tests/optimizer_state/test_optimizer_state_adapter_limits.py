"""Whole-bytes optimizer-state adapter resource-limit proofs."""

from dataclasses import replace
from io import BytesIO
from typing import Any, BinaryIO, cast

import pytest

from kamerton_canonical.configuration import ModelConfiguration, plan_parameter_shapes
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import NeuronResetGenerationEntry
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger_stream import (
    neuron_reset_generation_ledger_stream_identity,
)
from kamerton_canonical.optimizer.ports import OptimizerError, OptimizerResetMaterialError
from kamerton_canonical.optimizer.state_persistence import state_codec as state_codec_core
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    payload_identity,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    dump_state,
)
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import (
    OptimizerStateArtifactSources,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_artifact_composition import (
    dump_optimizer_state_to_sources,
    load_optimizer_state_from_sources,
)
from tests.configuration.configuration_authority_support import produced_configuration_authority
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    configuration_record,
    graph,
    optimizer,
    parameters,
)
from tests.optimizer_state.test_optimizer_state_semantics import _state_context
from tests.optimizer_state.test_optimizer_state_streaming import _MemorySource

_NARROWED_ADAPTER_BYTE_LIMIT = 5_000
_NEURON_RESET_GENERATION_MAXIMUM = 30_023_997


class WhenWholeBytesStateAdaptersCrossTheirResourceLimits:
    def should_refuse_a_nonrecord_ledger_in_the_operation_candidate(self) -> None:
        # Given: a valid optimizer state paired with a foreign ledger value
        _, state_candidate, *_ = _state_context()

        # When: the operation candidate validates its exact record types
        # Then: the foreign ledger is rejected immediately
        with pytest.raises(OptimizerError, match="ledger must use its exact record type"):
            OptimizerStateAndLedger(
                optimizer_state=state_candidate.optimizer_state,
                neuron_reset_generation_ledger=cast(Any, object()),
                source_configuration_sha256="a" * 64,
            )

    @pytest.mark.parametrize(
        ("payload", "byte_count", "message"),
        (
            pytest.param(cast(bytes, bytearray(b"x")), 1, "must be exact bytes", id="payload_type"),
            pytest.param(b"x", 0, "positive exact integer", id="byte_count"),
        ),
    )
    def should_refuse_invalid_payload_count_inputs(
        self, payload: bytes, byte_count: int, message: str
    ) -> None:
        # Given: one malformed whole-bytes payload-count input
        # When: the leaf count authenticator validates it
        # Then: runtime type and positivity are enforced without coercion
        with pytest.raises(OptimizerError, match=message):
            state_codec_core._matches_payload_count(
                payload=payload,
                expected_byte_count=byte_count,
                role="state test",
            )

    def should_refuse_state_bytes_above_the_compatibility_adapter_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid state whose exact TensorPack exceeds a narrowed adapter bound
        _, state_candidate, model, optimizer_configuration, registry = _state_context()
        monkeypatch.setattr(state_codec_core, "WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT", 1)

        # When: the compatibility dump evaluates its state resource budget
        # Then: it refuses before allocating resident state bytes
        with pytest.raises(OptimizerError, match="state TensorPack exceeds"):
            dump_state(
                bindings=bindings(model, optimizer_configuration, registry),
                candidate=state_candidate,
            )

    def should_refuse_ledger_bytes_above_the_compatibility_adapter_limit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: valid state below a narrowed bound and a valid ledger above it
        model = ModelConfiguration(
            input_width=1,
            model_width=1,
            intermediate_width=64,
            block_count=1,
            output_width=1,
            rms_epsilon=1.0e-6,
            output_bias=False,
        )
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        operation_bindings = bindings(model, optimizer_configuration, registry)
        state_candidate = candidate(model, optimizer_configuration, registry)
        ledger = replace(
            state_candidate.neuron_reset_generation_ledger,
            neuron_reset_generation_entries=tuple(
                NeuronResetGenerationEntry(
                    block_number=0,
                    intermediate_index=index,
                    neuron_reset_generation=_NEURON_RESET_GENERATION_MAXIMUM,
                )
                for index in range(model.intermediate_width)
            ),
        )
        candidate_with_ledger = replace(
            state_candidate,
            neuron_reset_generation_ledger=ledger,
        )
        parameter_plan = plan_parameter_shapes(model)
        state_byte_count = optimizer_state_resource_budget(
            parameter_plan, "adamw32"
        ).maximum_file_byte_count
        ledger_byte_count = neuron_reset_generation_ledger_stream_identity(
            parameter_plan, ledger
        ).byte_count
        monkeypatch.setattr(
            state_codec_core,
            "WHOLE_BYTES_ADAPTER_MAXIMUM_FILE_BYTE_COUNT",
            _NARROWED_ADAPTER_BYTE_LIMIT,
        )

        # When: the compatibility dump evaluates the independent ledger identity
        with pytest.raises(OptimizerError, match="neuron reset ledger exceeds"):
            dump_state(bindings=operation_bindings, candidate=candidate_with_ledger)

        # Then: the valid state is below the bound and only the ledger crosses it
        assert state_byte_count <= _NARROWED_ADAPTER_BYTE_LIMIT < ledger_byte_count


class WhenRunnerOwnsTheStageAdapter:
    def should_compose_the_bounded_dump_and_load_without_exposing_private_files(self) -> None:
        model = graph("adamw32")  # Given: runner authority and a state candidate
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        payload, count, digest = produced_configuration_authority(
            configuration_record(model, optimizer_configuration)
        )
        state_candidate = candidate(
            model,
            optimizer_configuration,
            registry,
            source_configuration_sha256=digest,
        )
        sources = dump_optimizer_state_to_sources(  # When: runner composes dump and load
            configuration_payload=payload,
            configuration_byte_count=count,
            configuration_digest=digest,
            parameter_registry=registry,
            candidate=state_candidate,
        )
        loaded = load_optimizer_state_from_sources(
            configuration_payload=payload,
            configuration_byte_count=count,
            configuration_digest=digest,
            parameter_registry=registry,
            sources=sources,
            descriptor_identity=payload_identity(sources.descriptor_bytes),
        )
        assert loaded.neuron_reset_generation_ledger == (  # Then: both partitions round-trip
            state_candidate.neuron_reset_generation_ledger
        )
        assert loaded.optimizer_state.optimizer_variant == (
            state_candidate.optimizer_state.optimizer_variant
        )

    def should_close_sources_when_descriptor_authentication_refuses_before_delegation(
        self,
    ) -> None:
        model = graph("adamw32")  # Given: runner sources and wrong descriptor identity
        optimizer_configuration = optimizer("adamw32")
        registry = parameters(model)
        buffered = dump_state(
            bindings=bindings(model, optimizer_configuration, registry),
            candidate=candidate(model, optimizer_configuration, registry),
        )
        state_source = _MemorySource(buffered.state_tensorpack_bytes)
        ledger_source = _MemorySource(buffered.neuron_reset_generation_ledger_bytes)
        sources = OptimizerStateArtifactSources(
            descriptor_bytes=buffered.descriptor_bytes,
            state_tensorpack_source=state_source,
            neuron_reset_generation_ledger_source=ledger_source,
        )
        payload, count, digest = produced_configuration_authority(
            configuration_record(model, optimizer_configuration)
        )

        with pytest.raises(ValueError, match="SHA-256 mismatch"):  # When: runner authenticates
            load_optimizer_state_from_sources(
                configuration_payload=payload,
                configuration_byte_count=count,
                configuration_digest=digest,
                parameter_registry=registry,
                sources=sources,
                descriptor_identity=PayloadIdentity(
                    byte_count=len(buffered.descriptor_bytes),
                    sha256="f" * 64,
                ),
            )
        assert state_source.closed and ledger_source.closed  # Then: both close on refusal


class _ReadRefusalStream(BytesIO):
    def read(self, size: int | None = -1) -> bytes:
        del size
        raise OSError("contained source read refusal")


class _ObservedBoundarySource:
    def __init__(self, payload: bytes, *, refuse_read: bool = False) -> None:
        self.payload = payload
        self.byte_count = len(payload)
        self.refuse_read = refuse_read
        self.open_count = 0
        self.close_count = 0

    def open_source(self) -> BinaryIO:
        self.open_count += 1
        return _ReadRefusalStream(self.payload) if self.refuse_read else BytesIO(self.payload)

    def close(self) -> None:
        self.close_count += 1


def _source_boundary_arguments(
    *,
    refuse_read: bool = False,
) -> tuple[dict[str, Any], _ObservedBoundarySource, _ObservedBoundarySource]:
    model = graph("adamw32")
    optimizer_configuration = optimizer("adamw32")
    registry = parameters(model)
    payload, count, digest = produced_configuration_authority(
        configuration_record(model, optimizer_configuration)
    )
    retained = dump_state(
        bindings=bindings(model, optimizer_configuration, registry),
        candidate=candidate(model, optimizer_configuration, registry),
    )
    state_source = _ObservedBoundarySource(retained.state_tensorpack_bytes, refuse_read=refuse_read)
    ledger_source = _ObservedBoundarySource(retained.neuron_reset_generation_ledger_bytes)
    sources = OptimizerStateArtifactSources(
        descriptor_bytes=retained.descriptor_bytes,
        state_tensorpack_source=state_source,
        neuron_reset_generation_ledger_source=ledger_source,
    )
    return (
        {
            "configuration_payload": payload,
            "configuration_byte_count": count,
            "configuration_digest": digest,
            "parameter_registry": registry,
            "sources": sources,
            "descriptor_identity": payload_identity(retained.descriptor_bytes),
        },
        state_source,
        ledger_source,
    )


@pytest.mark.parametrize(
    ("mutation", "message", "expected_closes"),
    (
        pytest.param("missing", "arguments are incomplete or unknown", 0, id="missing-argument"),
        pytest.param("unknown", "arguments are incomplete or unknown", 0, id="unknown-argument"),
        pytest.param("sources", "sources must be an exact", 0, id="foreign-sources"),
        pytest.param(
            "descriptor_identity", "descriptor_identity must be an exact", 1, id="identity"
        ),
    ),
)
def test_should_refuse_runner_source_load_when_public_arguments_are_malformed(
    mutation: str, message: str, expected_closes: int
) -> None:
    # Given: valid retained sources and one malformed argument at the runner ownership boundary
    arguments, state_source, ledger_source = _source_boundary_arguments()
    registry = arguments["parameter_registry"]
    before = {name: tensor.tobytes() for name, tensor in registry.items()}
    if mutation == "missing":
        arguments.pop("configuration_digest")
    elif mutation == "unknown":
        arguments["unknown"] = None
    else:
        arguments[mutation] = object()

    # When: runner admission validates the closed argument set and exact public record types
    # Then: no source opens or registry changes, and only acquired sources are closed once
    with pytest.raises(OptimizerResetMaterialError, match=message):
        load_optimizer_state_from_sources(**arguments)
    assert state_source.open_count == ledger_source.open_count == 0
    assert state_source.close_count == ledger_source.close_count == expected_closes
    assert {name: tensor.tobytes() for name, tensor in registry.items()} == before


def test_should_close_sources_once_when_delegated_state_reading_fails() -> None:
    # Given: a valid authenticated descriptor whose state source fails only when actually read
    arguments, state_source, ledger_source = _source_boundary_arguments(refuse_read=True)
    registry = arguments["parameter_registry"]
    before = {name: tensor.tobytes() for name, tensor in registry.items()}

    # When: runner admission delegates the real contained-state read to the bounded loader
    # Then: the original I/O error wins, both sources close once, and no state is published
    with pytest.raises(OSError, match="contained source read refusal"):
        load_optimizer_state_from_sources(**arguments)
    assert state_source.open_count == 1
    assert ledger_source.open_count == 0
    assert state_source.close_count == ledger_source.close_count == 1
    assert {name: tensor.tobytes() for name, tensor in registry.items()} == before
