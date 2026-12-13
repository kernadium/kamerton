"""Private seven-artifact capture from the engine-owned training transaction."""

import struct
from dataclasses import dataclass
from pathlib import Path

from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)

from kamerton_triton import engine
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.tensorpack import encode, read_tensor_pack

from .._artifact_budgets import artifact_budget, optimizer_budget
from .._ordinary_execution import _declared_artifacts, backward_payloads, output_record
from ._train_admission import TrainingAdmission
from ._train_execution import NativeTrainingPublication, ResidentTrainingPublication
from ._train_inputs import TrainingInputs
from .training_step import TrainingStepResult


@dataclass(frozen=True, slots=True)
class CapturedTrainingOutputs:
    """All seven verified private outputs and their common fresh generation."""

    artifacts: dict[Path, bytes]
    references: tuple[RequestArtifactReference, ...]
    parameter_generation_id: str
    completed_steps: int


def training_state_payloads(
    admission: TrainingAdmission,
    inputs: TrainingInputs,
    native: NativeTrainingPublication | ResidentTrainingPublication,
    *,
    step_count: int = 1,
) -> dict[str, bytes]:
    configuration = admission.configuration
    artifact = native.parameter_artifact
    observed = engine.authenticate_graph_parameters(
        configuration, native.parameter_payload, artifact.sha256
    )
    state = native.state_dump
    descriptor = decode_optimizer_state_artifact(
        state.payloads.descriptor_bytes,
        expected_byte_count=state.descriptor_identity.byte_count,
        expected_sha256=state.descriptor_identity.sha256,
    )
    records = read_tensor_pack(
        state.payloads.state_tensorpack_bytes,
        descriptor.state_tensorpack.sha256,
        optimizer_budget(configuration),
    )
    generation = native.parameters.parameter_generation_id
    if (
        observed.byte_count != artifact.byte_count
        or observed.parameter_fingerprint != artifact.parameter_fingerprint
        or artifact.parameter_generation_id != generation
        or artifact.parameter_generation_id == artifact.parameter_fingerprint
        or descriptor.parameter_generation_id != generation
        or native.optimizer_state.parameter_generation_id != generation
        or generation == inputs.parameters.parameter_generation_id
        or descriptor.configuration_sha256 != configuration.configuration_sha256
        or descriptor.state_tensorpack != payload_identity(state.payloads.state_tensorpack_bytes)
        or descriptor.neuron_reset_generation_ledger
        != payload_identity(state.payloads.neuron_reset_generation_ledger_bytes)
        or state.payloads.neuron_reset_generation_ledger_bytes
        != inputs.payloads["neuron_reset_ledger"]
        or struct.unpack("<Q", records.find("optimizer_state.update_count").payload)[0]
        != inputs.update_count + step_count
        or native.optimizer_state.cohort_ages.update_count != inputs.update_count + step_count
    ):
        raise RuntimeError("native next parameter/state/ledger publication is not one transaction")
    return {
        "next_parameters": native.parameter_payload,
        "next_optimizer_state_tensorpack": state.payloads.state_tensorpack_bytes,
        "next_optimizer_state": state.payloads.descriptor_bytes,
        "next_neuron_reset_ledger": state.payloads.neuron_reset_generation_ledger_bytes,
    }


def _graph_payloads(
    admission: TrainingAdmission, inputs: TrainingInputs, result: TrainingStepResult
) -> dict[str, bytes]:
    if type(result) is not TrainingStepResult:
        raise TypeError("ordinary train-step requires an exact native TrainingStepResult")
    configuration = admission.configuration
    workload = configuration.require_workload(loss_required=True)
    model = configuration.model_configuration
    dtype = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    payloads = backward_payloads(
        configuration, result, inputs.parameters.parameter_generation_id, inputs.batch_identity
    )
    payloads["output"] = encode(
        (
            output_record(
                "output", result.output, ((workload.batch_size, model.output_width), dtype)
            ),
        ),
        artifact_budget(configuration, "output"),
    )
    return payloads


def training_outputs(
    request: ParsedRequest,
    admission: TrainingAdmission,
    inputs: TrainingInputs,
    native: NativeTrainingPublication,
) -> CapturedTrainingOutputs:
    """Serialize all incoming graph results and fresh next state before any final link."""

    payloads = _graph_payloads(admission, inputs, native.result)
    payloads.update(training_state_payloads(admission, inputs, native))
    return capture_training_payloads(
        request, admission, payloads, native.parameter_artifact.parameter_generation_id
    )


def capture_training_payloads(
    request: ParsedRequest,
    admission: TrainingAdmission,
    payloads: dict[str, bytes],
    generation: str,
    *,
    completed_steps: int = 1,
) -> CapturedTrainingOutputs:
    """Bind exactly the declared final payloads without exposing private intermediate steps."""

    artifacts, references = _declared_artifacts(request, admission, payloads)
    return CapturedTrainingOutputs(artifacts, references, generation, completed_steps)
