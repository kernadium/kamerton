"""Focused round-trip and semantic-corruption checks for runner artifact records."""

from dataclasses import replace
from typing import BinaryIO, cast

import numpy as np
import pytest

from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.artifact_ports import (
    OptimizerArtifactMember,
    OptimizerArtifactStageSet,
    OptimizerBoundedByteSink,
    OptimizerBoundedByteSource,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
)
from kamerton_canonical.optimizer.ports import OptimizerError, OptimizerParameterPlan
from kamerton_canonical.optimizer.state_persistence import state_streaming as streaming_core
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    OptimizerStateArtifact,
    decode_optimizer_state_artifact,
    optimizer_state_artifact_sha256,
)
from kamerton_canonical.optimizer.state_persistence.state_codec import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
)
from kamerton_canonical.optimizer.state_persistence.state_streaming import dump_state_to_stage_set
from kamerton_canonical.runner.artifacts.artifact_records import (
    gradient_records,
    gradients_from_records,
    parameter_records,
    parameters_from_records,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_artifact_stage import (
    runner_optimizer_artifact_stage_set,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorPackWriteReceipt,
    TensorRecord,
    decode_tensorpack,
    encode_tensorpack,
    tensorpack_sha256,
)
from tests.optimizer_state.optimizer_state_codec_support import dumped_context


def _graph_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=64,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _registry(
    configuration: ModelConfiguration, *, gradient: bool = False
) -> dict[str, FloatTensor]:
    registry: dict[str, FloatTensor] = {}
    for spec_number, spec in enumerate(parameter_specs(configuration)):
        values = np.arange(np.prod(spec.shape), dtype=np.float32).reshape(spec.shape)
        scale = np.float32(-0.001 if gradient else 0.001)
        registry[spec.name] = (values + np.float32(spec_number + 1)) * scale
    return registry


def _wire_round_trip(records: tuple[TensorRecord, ...]) -> tuple[TensorRecord, ...]:
    encoded = encode_tensorpack(records)
    return decode_tensorpack(
        encoded,
        expected_sha256=tensorpack_sha256(encoded),
        resource_budget=TensorPackResourceBudget(
            maximum_file_byte_count=len(encoded),
            maximum_tensor_count=len(records),
            maximum_total_payload_byte_count=sum(len(record.payload) for record in records),
        ),
    )


def _assert_immutable(tensor: np.ndarray) -> None:
    assert not tensor.flags.writeable
    with pytest.raises(ValueError):
        tensor.flags.writeable = True


class WhenParameterAndGradientArtifactsRoundTrip:
    @pytest.mark.parametrize(
        "artifact_role",
        (
            pytest.param("parameters", id="parameters"),
            pytest.param("gradients", id="gradients"),
        ),
    )
    def should_preserve_exact_registry_bytes_and_immutable_ownership(
        self, artifact_role: str
    ) -> None:
        # Given: one complete canonical parameter or gradient registry
        configuration = _graph_configuration()
        registry = _registry(configuration, gradient=artifact_role == "gradients")

        # When: the registry makes an authenticated TensorPack round trip
        if artifact_role == "parameters":
            decoded = parameters_from_records(
                configuration,
                _wire_round_trip(parameter_records(configuration, registry)),
            )
        else:
            decoded = gradients_from_records(
                configuration,
                _wire_round_trip(gradient_records(configuration, registry)),
            )

        # Then: names, exact bytes, and immutable ownership are preserved
        assert tuple(decoded) == tuple(registry)
        for expected, observed in zip(registry.values(), decoded.values(), strict=True):
            assert observed.tobytes(order="C") == expected.tobytes(order="C")
            _assert_immutable(observed)


class WhenArtifactRecordsAreSemanticallyCorrupt:
    @pytest.mark.parametrize(
        ("corruption", "message"),
        (
            pytest.param("missing", "inventory", id="missing-record"),
            pytest.param("mistyped", "dtype or shape", id="mistyped-record"),
        ),
    )
    def should_refuse_a_corrupt_parameter_inventory(self, corruption: str, message: str) -> None:
        # Given: a decoded parameter inventory with one selected semantic corruption
        configuration = _graph_configuration()
        records = _wire_round_trip(parameter_records(configuration, _registry(configuration)))
        if corruption == "missing":
            corrupt_records = records[:-1]
        else:
            first = records[0]
            mistyped = replace(
                first,
                dtype=TensorDType.FP64,
                payload=np.zeros(first.shape, dtype="<f8").tobytes(order="C"),
            )
            corrupt_records = (mistyped, *records[1:])

        # When: domain admission consumes the corrupt inventory
        # Then: it rejects rather than accepting semantically invalid tensors
        with pytest.raises(CanonicalReferenceError, match=message):
            parameters_from_records(configuration, corrupt_records)


class _TrackingSource:
    def __init__(self, delegate: OptimizerBoundedByteSource, *, fail_open: bool) -> None:
        self.delegate = delegate
        self.byte_count = delegate.byte_count
        self.fail_open = fail_open
        self.closed = False

    def open_source(self) -> BinaryIO:
        if self.fail_open:
            raise OSError("injected staged-source failure")
        return self.delegate.open_source()

    def close(self) -> None:
        self.closed = True
        self.delegate.close()


class _StageWrapper:
    def __init__(
        self,
        *,
        wrong_seal_member: OptimizerArtifactMember | None = None,
        fail_open_member: OptimizerArtifactMember | None = None,
        fail_complete: bool = False,
    ) -> None:
        self.delegate = runner_optimizer_artifact_stage_set()
        self.wrong_seal_member = wrong_seal_member
        self.fail_open_member = fail_open_member
        self.fail_complete = fail_complete
        self.reopened: dict[OptimizerArtifactMember, list[_TrackingSource]] = {}
        self.aborted = False

    def open_member(
        self, member: OptimizerArtifactMember, maximum_byte_count: int
    ) -> OptimizerBoundedByteSink:
        return self.delegate.open_member(member, maximum_byte_count)

    def seal(self, member: OptimizerArtifactMember) -> str:
        observed = self.delegate.seal(member)
        return "0" * 64 if member == self.wrong_seal_member else observed

    def reopen(self, member: OptimizerArtifactMember) -> OptimizerBoundedByteSource:
        source = _TrackingSource(
            self.delegate.reopen(member),
            fail_open=member == self.fail_open_member,
        )
        self.reopened.setdefault(member, []).append(source)
        return source

    def complete(self) -> None:
        if self.fail_complete:
            raise OSError("injected completion failure")
        self.delegate.complete()

    def abort(self) -> None:
        self.aborted = True
        self.delegate.abort()


def _context() -> tuple[
    OptimizerStateBindings,
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
]:
    return dumped_context("adamw32")


class WhenTensorPackStagingHasNotReachedPublicationReadiness:
    def should_refuse_publication_before_a_staged_source_is_opened(self) -> None:
        # Given: a fresh adapter without a sealed verification source
        adapter = streaming_core._TensorPackStageAdapter(runner_optimizer_artifact_stage_set(), 8)
        receipt = TensorPackWriteReceipt(file_byte_count=1, sha256="0" * 64)
        # When: publication is attempted out of order
        # Then: the adapter refuses and remains safely abortable
        with pytest.raises(OptimizerError, match="not ready"):
            adapter.publish_create_once(receipt)
        adapter.abort()

    def should_refuse_a_staged_identity_that_disagrees_with_the_receipt(self) -> None:
        # Given: one sealed staged byte and a forged receipt digest
        adapter = streaming_core._TensorPackStageAdapter(runner_optimizer_artifact_stage_set(), 8)
        sink = adapter.open_staging()
        assert sink.write(b"x") == 1
        sink.close()
        verification = adapter.open_staged_source()
        verification.close()
        # When: set publication binds the staged identity
        # Then: the forged receipt is refused before completion
        with pytest.raises(OptimizerError, match="identity changed"):
            adapter.publish_create_once(TensorPackWriteReceipt(file_byte_count=1, sha256="0" * 64))
        adapter.abort()


class WhenPrivateStageSelfChecksDetectInconsistentEvidence:
    def should_refuse_a_ledger_whose_sealed_digest_changes_between_passes(self) -> None:
        # Given: a valid ledger and a stage returning a forged seal identity
        operation_bindings, state_candidate, _ = _context()
        stage = _StageWrapper(wrong_seal_member="neuron_reset_generation_ledger")
        # When: the ledger is encoded, sealed, and compared with its first-pass identity
        # Then: disagreement refuses before any descriptor is staged
        with pytest.raises(OptimizerError, match="changed between staging passes"):
            streaming_core._stage_ledger(
                stage,
                operation_bindings.parameter_plan,
                state_candidate.neuron_reset_generation_ledger,
            )
        stage.abort()

    def should_close_a_ledger_verification_source_when_opening_its_stream_fails(self) -> None:
        # Given: a correctly sealed ledger whose verification source cannot open
        operation_bindings, state_candidate, _ = _context()
        stage = _StageWrapper(fail_open_member="neuron_reset_generation_ledger")
        # When: semantic reread opens the staged source
        # Then: the failed source is closed before the exception escapes
        with pytest.raises(OSError, match="staged-source failure"):
            streaming_core._stage_ledger(
                stage,
                operation_bindings.parameter_plan,
                state_candidate.neuron_reset_generation_ledger,
            )
        assert stage.reopened["neuron_reset_generation_ledger"][-1].closed
        stage.abort()

    def should_refuse_a_ledger_whose_authenticated_reread_changes_semantics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: stable staged bytes but a decoder dependency returning a foreign ledger
        operation_bindings, state_candidate, _ = _context()
        stage = _StageWrapper()
        foreign = create_neuron_reset_generation_ledger_root("b" * 64)

        def foreign_ledger(
            _parameter_plan: OptimizerParameterPlan,
            _stream: BinaryIO,
            *,
            expected_byte_count: int,
            expected_sha256: str,
        ) -> NeuronResetGenerationLedger:
            del expected_byte_count, expected_sha256
            return foreign

        monkeypatch.setattr(
            streaming_core,
            "read_neuron_reset_generation_ledger_stream",
            foreign_ledger,
        )
        # When: the staged semantic reread is compared with the input ledger
        # Then: the self-check refuses the inconsistent dependency result
        with pytest.raises(OptimizerError, match="semantic reread mismatch"):
            streaming_core._stage_ledger(
                stage,
                operation_bindings.parameter_plan,
                state_candidate.neuron_reset_generation_ledger,
            )
        stage.abort()

    def should_refuse_a_descriptor_whose_typed_reread_changes_semantics(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: stable descriptor bytes but a decoder dependency returning changed typed data
        _, _, payloads = _context()
        descriptor = decode_optimizer_state_artifact(
            payloads.descriptor_bytes,
            expected_byte_count=len(payloads.descriptor_bytes),
            expected_sha256=optimizer_state_artifact_sha256(payloads.descriptor_bytes),
        )
        stage = _StageWrapper()

        def foreign_descriptor(
            _payload: bytes, *, expected_byte_count: int, expected_sha256: str
        ) -> OptimizerStateArtifact:
            del expected_byte_count, expected_sha256
            return replace(descriptor, configuration_sha256="b" * 64)

        monkeypatch.setattr(streaming_core, "decode_optimizer_state_artifact", foreign_descriptor)
        # When: descriptor staging performs its typed reread
        # Then: the semantic self-check refuses the changed result
        with pytest.raises(OptimizerError, match="descriptor reread mismatch"):
            streaming_core._stage_descriptor(stage, descriptor)
        stage.abort()


class WhenACompleteDumpCannotPublishItsStageSet:
    def should_refuse_a_foreign_stage_set_before_candidate_work(self) -> None:
        # Given: valid bindings and state but an object outside the stage-set port
        operation_bindings, state_candidate, _ = _context()
        # When: streamed dump authenticates its destination seam
        # Then: it refuses before staging any artifact member
        with pytest.raises(OptimizerError, match="must implement OptimizerArtifactStageSet"):
            dump_state_to_stage_set(
                bindings=operation_bindings,
                candidate=state_candidate,
                stage_set=cast(OptimizerArtifactStageSet, object()),
            )

    def should_close_both_final_sources_when_set_completion_fails(self) -> None:
        # Given: a stage that succeeds through all three members but refuses completion
        operation_bindings, state_candidate, _ = _context()
        stage = _StageWrapper(fail_complete=True)
        # When: the final atomic set publication fails
        # Then: both final reopened sources close and the private set aborts
        with pytest.raises(OSError, match="completion failure"):
            dump_state_to_stage_set(
                bindings=operation_bindings,
                candidate=state_candidate,
                stage_set=stage,
            )
        assert stage.reopened["state_tensorpack"][-1].closed
        assert stage.reopened["neuron_reset_generation_ledger"][-1].closed
        assert stage.aborted
