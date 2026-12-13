"""Private five-artifact capture from the engine-owned reset transaction, verified as one unit.

PROTOCOL-001 neuron_reset_event_output: pre identities match the authenticated inputs, post
parameter and ledger identities match the published outputs, the event repeats the action identity,
and the post-reset parameter fingerprint is recomputed from the published parameter bytes.
"""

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
from kamerton_python_shared.optimizer.reset.values import (
    ResetEventSourceJoin,
    reset_event_matches_transaction,
)

from kamerton_triton import engine
from kamerton_triton.tensorpack import read_tensor_pack

from .._artifact_budgets import optimizer_budget
from .._ordinary_execution import _declared_artifacts
from ._reset_admission import ResetAdmission
from ._reset_execution import NativeResetPublication
from ._reset_inputs import ResetInputs


@dataclass(frozen=True, slots=True)
class CapturedResetOutputs:
    """All five verified private outputs keyed by their committed destinations."""

    artifacts: dict[Path, bytes]
    references: tuple[RequestArtifactReference, ...]


def _require_one_transaction(
    request: ParsedRequest,
    admission: ResetAdmission,
    inputs: ResetInputs,
    native: NativeResetPublication,
) -> None:
    configuration, result = admission.configuration, native.result
    artifact, event, state = native.parameter_artifact, result.event, native.state_dump
    observed = engine.authenticate_graph_parameters(
        configuration, native.parameter_payload, artifact.sha256
    )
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
    ledger = state.payloads.neuron_reset_generation_ledger_bytes
    generation = event.post_parameter_generation_id
    incoming = inputs.state.descriptor.parameter_generation_id
    incoming_count = next(
        item.payload for item in inputs.state.records if item.name == "optimizer_state.update_count"
    )
    if (
        observed.parameter_fingerprint != artifact.parameter_fingerprint
        or artifact.parameter_generation_id != generation
        or descriptor.parameter_generation_id != generation
        or result.state_and_ledger.optimizer_state.parameter_generation_id != generation
        or generation == incoming
        or not reset_event_matches_transaction(
            event,
            result,
            ResetEventSourceJoin(
                incoming,
                lambda: request.request_sha256,
                lambda: inputs.payloads["neuron_reset_ledger"],
            ),
            ledger,
        )
        or descriptor.configuration_sha256 != configuration.configuration_sha256
        or descriptor.state_tensorpack != payload_identity(state.payloads.state_tensorpack_bytes)
        or descriptor.neuron_reset_generation_ledger != payload_identity(ledger)
        or records.find("optimizer_state.update_count").payload != incoming_count
    ):
        raise RuntimeError("native reset parameter/state/ledger/event are not one transaction")


def reset_outputs(
    request: ParsedRequest,
    admission: ResetAdmission,
    inputs: ResetInputs,
    native: NativeResetPublication,
) -> CapturedResetOutputs:
    """Verify the complete next state and event, then bind every declared output reference."""

    _require_one_transaction(request, admission, inputs, native)
    state = native.state_dump.payloads
    payloads = {
        "next_parameters": native.parameter_payload,
        "next_optimizer_state_tensorpack": state.state_tensorpack_bytes,
        "next_optimizer_state": state.descriptor_bytes,
        "next_neuron_reset_ledger": state.neuron_reset_generation_ledger_bytes,
        "neuron_reset_event": native.result.event_payload,
    }
    artifacts, references = _declared_artifacts(request, admission, payloads)
    return CapturedResetOutputs(artifacts, references)


__all__ = ["CapturedResetOutputs", "reset_outputs"]
