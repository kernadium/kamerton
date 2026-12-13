"""Atomic adoption-order and core-signature checks for optimizer-state load."""

import inspect
import json
from dataclasses import dataclass, replace

import pytest
import rfc8785

from kamerton_canonical.configuration import ModelConfiguration, OptimizerConfiguration
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import OptimizerResetMaterialError
from kamerton_canonical.optimizer.state_persistence import state_codec
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT,
    PayloadIdentity,
    payload_identity,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
    dump_state,
    load_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    dump_optimizer_state,
    load_optimizer_state,
)
from kamerton_canonical.tensorpack import (
    TensorPackResourceBudget,
    TensorRecord,
    decode_tensorpack,
)
from tests.configuration.configuration_authority_support import produced_configuration_authority
from tests.optimizer_state.optimizer_state_codec_support import (
    CONFIGURATION_DIGEST as _CONFIGURATION_DIGEST,
)
from tests.optimizer_state.optimizer_state_codec_support import bindings as state_bindings
from tests.optimizer_state.optimizer_state_codec_support import (
    candidate,
    configuration_record,
    dumped,
    graph,
    loaded,
    optimizer,
    parameters,
)
from tests.optimizer_state.optimizer_state_codec_support import dumped as _dump
from tests.optimizer_state.optimizer_state_codec_support import loaded as _load


@dataclass(frozen=True)
class _PreparedRunnerState:
    configuration: ModelConfiguration
    optimizer_configuration: OptimizerConfiguration
    parameter_registry: dict[str, FloatTensor]
    configuration_payload: bytes
    configuration_byte_count: int
    configuration_digest: str
    state_candidate: OptimizerStateAndLedger


def _prepared_runner_state() -> _PreparedRunnerState:
    """Prepare the shared complete configuration authority for runner-load cases."""
    configuration = graph("adamw32")
    optimizer_configuration = optimizer("adamw32")
    parameter_registry = parameters(configuration)
    record = configuration_record(configuration, optimizer_configuration)
    configuration_payload, configuration_byte_count, configuration_digest = (
        produced_configuration_authority(record)
    )
    state_candidate = candidate(
        configuration,
        optimizer_configuration,
        parameter_registry,
        source_configuration_sha256=configuration_digest,
    )
    return _PreparedRunnerState(
        configuration=configuration,
        optimizer_configuration=optimizer_configuration,
        parameter_registry=parameter_registry,
        configuration_payload=configuration_payload,
        configuration_byte_count=configuration_byte_count,
        configuration_digest=configuration_digest,
        state_candidate=state_candidate,
    )


class WhenLoadStatePreparesAnAtomicCandidate:
    def should_authenticate_both_payload_identities_before_any_decode(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: wrappers recording identity authentication and semantic decoding order
        graph, optimizer, parameters, _, payloads = dumped("adamw32")
        events: list[str] = []
        original_ledger_sha = neuron_reset_generation_ledger_sha256
        original_tensor_decode = decode_tensorpack

        def ledger_sha(payload: bytes) -> str:
            events.append("ledger_identity")
            return original_ledger_sha(payload)

        def tensor_decode(
            tensorpack_bytes: bytes,
            *,
            expected_sha256: str,
            resource_budget: TensorPackResourceBudget,
        ) -> tuple[TensorRecord, ...]:
            assert "ledger_identity" in events
            events.append("state_decode")
            return original_tensor_decode(
                tensorpack_bytes,
                expected_sha256=expected_sha256,
                resource_budget=resource_budget,
            )

        monkeypatch.setattr(state_codec, "neuron_reset_generation_ledger_sha256", ledger_sha)
        monkeypatch.setattr(state_codec, "decode_tensorpack", tensor_decode)

        # When: load prepares the nonpersisted result
        result = loaded(payloads, graph, optimizer, parameters)

        # Then: both complete-file identities preceded any semantic state decode
        assert type(result) is OptimizerStateAndLedger
        assert events == ["ledger_identity", "state_decode"]

    def should_keep_model_configuration_out_of_core_codec_signatures(self) -> None:
        # Given: the two optimizer-owned core codec operations
        signatures = f"{inspect.signature(load_state)} {inspect.signature(dump_state)}"
        source = inspect.getsource(OptimizerStateBindings)

        # When: their declared boundary is inspected
        # Then: only the five-field plan crosses; Model/ModelConfiguration never does
        assert "ModelConfiguration" not in signatures + source


class WhenDumpStateBuildsCanonicalPayloads:
    def should_invoke_one_complete_load_for_self_validation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one authenticated candidate and a wrapper around the complete load operation
        graph_configuration, optimizer_configuration, parameter_registry, state_candidate, _ = (
            dumped("adamw32")
        )
        bindings = state_bindings(
            graph_configuration,
            optimizer_configuration,
            parameter_registry,
        )
        observed: list[OptimizerStateArtifactPayloads] = []
        complete_load = state_codec.load_state

        def recording_load(
            *,
            bindings: OptimizerStateBindings,
            payloads: OptimizerStateArtifactPayloads,
            descriptor_byte_count: int,
            descriptor_sha256: str,
        ) -> OptimizerStateAndLedger:
            observed.append(payloads)
            return complete_load(
                bindings=bindings,
                payloads=payloads,
                descriptor_byte_count=descriptor_byte_count,
                descriptor_sha256=descriptor_sha256,
            )

        monkeypatch.setattr(state_codec, "load_state", recording_load)

        # When: dump constructs each canonical byte payload once
        payloads = state_codec.dump_state(bindings=bindings, candidate=state_candidate)

        # Then: the exact produced set passed through one complete load before publication
        assert observed == [payloads]


class WhenRunnerComposesOptimizerStatePersistence:
    def should_refuse_an_incomplete_exact_descriptor_identity_before_field_access(self) -> None:
        # Given: valid state payloads plus an exact descriptor identity with uninitialized slots
        configuration = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        parameter_registry = parameters(configuration)
        configuration_payload, configuration_byte_count, configuration_digest = (
            produced_configuration_authority(
                configuration_record(configuration, optimizer_configuration)
            )
        )
        payloads = dump_optimizer_state(
            configuration_payload=configuration_payload,
            configuration_byte_count=configuration_byte_count,
            configuration_digest=configuration_digest,
            parameter_registry=parameter_registry,
            candidate=candidate(
                configuration,
                optimizer_configuration,
                parameter_registry,
                source_configuration_sha256=configuration_digest,
            ),
        )

        # When: runner load snapshots the hostile exact outer identity
        # Then: it returns a typed refusal rather than leaking AttributeError
        with pytest.raises(OptimizerResetMaterialError, match="complete PayloadIdentity"):
            load_optimizer_state(
                configuration_payload=configuration_payload,
                configuration_byte_count=configuration_byte_count,
                configuration_digest=configuration_digest,
                parameter_registry=parameter_registry,
                payloads=payloads,
                descriptor_identity=object.__new__(PayloadIdentity),
            )

    def should_bind_dump_and_load_to_the_complete_configuration_record(self) -> None:
        # Given: one complete training configuration, live registry, state, and ledger
        prepared = _prepared_runner_state()

        # When: runner composes dump and load without a graph-only digest projection
        payloads = dump_optimizer_state(
            configuration_payload=prepared.configuration_payload,
            configuration_byte_count=prepared.configuration_byte_count,
            configuration_digest=prepared.configuration_digest,
            parameter_registry=prepared.parameter_registry,
            candidate=prepared.state_candidate,
        )
        result = load_optimizer_state(
            configuration_payload=prepared.configuration_payload,
            configuration_byte_count=prepared.configuration_byte_count,
            configuration_digest=prepared.configuration_digest,
            parameter_registry=prepared.parameter_registry,
            payloads=payloads,
            descriptor_identity=payload_identity(payloads.descriptor_bytes),
        )

        # Then: both complete operation values survive and exact payload bytes rematerialize
        assert result.neuron_reset_generation_ledger == (
            prepared.state_candidate.neuron_reset_generation_ledger
        )
        assert (
            dump_optimizer_state(
                configuration_payload=prepared.configuration_payload,
                configuration_byte_count=prepared.configuration_byte_count,
                configuration_digest=prepared.configuration_digest,
                parameter_registry=prepared.parameter_registry,
                candidate=result,
            )
            == payloads
        )

    def should_accept_compatible_state_under_changed_execution_authority(self) -> None:
        # Given: payloads dumped under one complete execution configuration
        prepared = _prepared_runner_state()
        payloads = dump_optimizer_state(
            configuration_payload=prepared.configuration_payload,
            configuration_byte_count=prepared.configuration_byte_count,
            configuration_digest=prepared.configuration_digest,
            parameter_registry=prepared.parameter_registry,
            candidate=prepared.state_candidate,
        )

        # When: load uses an otherwise equal record with a different execution authority
        changed_payload, changed_count, changed_digest = produced_configuration_authority(
            configuration_record(
                prepared.configuration, prepared.optimizer_configuration, device_id="other"
            )
        )
        loaded = load_optimizer_state(
            configuration_payload=changed_payload,
            configuration_byte_count=changed_count,
            configuration_digest=changed_digest,
            parameter_registry=prepared.parameter_registry,
            payloads=payloads,
            descriptor_identity=payload_identity(payloads.descriptor_bytes),
        )

        # Then: compatibility admits it while preserving authenticated source provenance
        assert loaded.source_configuration_sha256 == prepared.configuration_digest
        assert (
            dump_optimizer_state(
                configuration_payload=changed_payload,
                configuration_byte_count=changed_count,
                configuration_digest=changed_digest,
                parameter_registry=prepared.parameter_registry,
                candidate=loaded,
            )
            == payloads
        )

    def should_name_the_first_incompatible_live_configuration_field(self) -> None:
        # Given: state produced with one authenticated beta configuration
        configuration = graph("adamw32")
        source_optimizer = optimizer("adamw32")
        parameter_registry = parameters(configuration)
        source_payload, source_count, source_digest = produced_configuration_authority(
            configuration_record(configuration, source_optimizer)
        )
        payloads = dump_optimizer_state(
            configuration_payload=source_payload,
            configuration_byte_count=source_count,
            configuration_digest=source_digest,
            parameter_registry=parameter_registry,
            candidate=candidate(
                configuration,
                source_optimizer,
                parameter_registry,
                source_configuration_sha256=source_digest,
            ),
        )
        target_optimizer = replace(source_optimizer, beta_one=0.75, beta_two=0.5)
        target_payload, target_count, target_digest = produced_configuration_authority(
            configuration_record(configuration, target_optimizer)
        )

        # When: load independently derives the target projection
        # Then: it rejects at the first differing field, before beta_two
        with pytest.raises(ValueError, match=r"incompatible at field beta_one$"):
            load_optimizer_state(
                configuration_payload=target_payload,
                configuration_byte_count=target_count,
                configuration_digest=target_digest,
                parameter_registry=parameter_registry,
                payloads=payloads,
                descriptor_identity=payload_identity(payloads.descriptor_bytes),
            )

    @pytest.mark.parametrize("identity", ("byte_count", "digest"), ids=("byte_count", "digest"))
    def should_refuse_invalid_configuration_payload_identity(self, identity: str) -> None:
        # Given: canonical persisted state and one independently corrupted config identity field
        configuration = graph("adamw32")
        optimizer_configuration = optimizer("adamw32")
        parameter_registry = parameters(configuration)
        configuration_payload, byte_count, digest = produced_configuration_authority(
            configuration_record(configuration, optimizer_configuration)
        )
        candidate_value = candidate(
            configuration,
            optimizer_configuration,
            parameter_registry,
            source_configuration_sha256=digest,
        )

        # When: dump authenticates the supplied count or digest before constructing any output
        # Then: the configuration owner refuses the mismatch
        with pytest.raises(ValueError, match=r"configuration (byte count|SHA-256) mismatch"):
            dump_optimizer_state(
                configuration_payload=configuration_payload,
                configuration_byte_count=byte_count + (identity == "byte_count"),
                configuration_digest=("f" * 64 if identity == "digest" else digest),
                parameter_registry=parameter_registry,
                candidate=candidate_value,
            )


class WhenTheOuterDescriptorBytesAreNotClosedCanonicalJson:
    @pytest.mark.parametrize(
        "mutation",
        ("noncanonical", "trailing", "duplicate", "unknown"),
        ids=("noncanonical", "trailing", "duplicate", "unknown"),
    )
    def should_refuse_each_persisted_format_violation(self, mutation: str) -> None:
        # Given: descriptor bytes with valid external count/SHA but invalid JSON form
        graph, optimizer, parameters, _, payloads = _dump("adamw32")
        if mutation == "noncanonical":
            document = json.loads(payloads.descriptor_bytes)
            descriptor_bytes = json.dumps(document, separators=(", ", ": ")).encode()
        elif mutation == "trailing":
            descriptor_bytes = payloads.descriptor_bytes + b"\n"
        elif mutation == "duplicate":
            duplicate = b'"configuration_sha256":"' + _CONFIGURATION_DIGEST.encode() + b'",'
            descriptor_bytes = b"{" + duplicate + payloads.descriptor_bytes[1:]
        else:
            document = json.loads(payloads.descriptor_bytes)
            document["unknown"] = 0
            descriptor_bytes = rfc8785.dumps(document)
        if len(descriptor_bytes) > MAXIMUM_OPTIMIZER_STATE_DESCRIPTOR_BYTE_COUNT:
            with pytest.raises(ValueError, match="adapter limit"):
                replace(payloads, descriptor_bytes=descriptor_bytes)
            return
        malformed = replace(payloads, descriptor_bytes=descriptor_bytes)
        # When: load authenticates and parses the complete outer descriptor
        # Then: canonicality, trailing data, duplicates, and unknown fields all refuse
        with pytest.raises(ValueError):
            _load(malformed, graph, optimizer, parameters)
