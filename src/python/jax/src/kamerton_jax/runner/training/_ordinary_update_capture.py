"""One native JAX optimizer-update state capture used by isolated and training transactions."""

import hashlib
import struct

from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)

from kamerton_jax import engine, optimizer
from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters

from .._artifact_budgets import artifact_budget, parameter_budget
from .._ordinary_graph import tensor_records
from .._ordinary_state_capture import capture_parameter_state
from .._state_inputs import AuthenticatedInitialState
from .optimizer_state import compose_optimizer_state_dump


def capture_update_state(
    configuration: ConfigurationRecord,
    initial: AuthenticatedInitialState,
    ledger_bytes: bytes,
    native: tuple[engine.ParameterRegistry, optimizer.OptimizerStateAndLedger],
    expected_count: int,
) -> dict[str, bytes]:
    """Capture and independently join complete parameter/state/ledger/count authority."""
    parameters, state_and_ledger = native
    parameter_payload, artifact = capture_parameter_state(
        configuration, parameters, parameter_budget(configuration)
    )
    observed = authenticate_graph_parameters(
        configuration, parameter_payload, artifact.sha256, parameter_budget(configuration)
    )
    state = compose_optimizer_state_dump(configuration, parameters, state_and_ledger)
    descriptor = decode_optimizer_state_artifact(
        state.payloads.descriptor_bytes,
        expected_byte_count=state.descriptor_identity.byte_count,
        expected_sha256=state.descriptor_identity.sha256,
    )
    records = tensor_records(
        state.payloads.state_tensorpack_bytes,
        descriptor.state_tensorpack.sha256,
        resource_budget=artifact_budget(configuration, "optimizer_state_tensorpack"),
    )
    count = struct.unpack(
        "<Q", next(item for item in records if item.name == "optimizer_state.update_count").payload
    )[0]
    generation = parameters.parameter_generation_id
    if (
        observed.byte_count != artifact.byte_count
        or observed.parameter_fingerprint != artifact.parameter_fingerprint
        or artifact.parameter_generation_id != generation
        or generation == artifact.parameter_fingerprint
        or descriptor.parameter_generation_id != generation
        or state_and_ledger.optimizer_state.parameter_generation_id != generation
        or generation == initial.parameters.parameter_generation_id
        or descriptor.configuration_sha256
        != hashlib.sha256(serialize_configuration(configuration)).hexdigest()
        or descriptor.state_tensorpack != payload_identity(state.payloads.state_tensorpack_bytes)
        or descriptor.neuron_reset_generation_ledger
        != payload_identity(state.payloads.neuron_reset_generation_ledger_bytes)
        or count != expected_count
        or state_and_ledger.optimizer_state.cohort_ages.update_count != count
        or state.payloads.neuron_reset_generation_ledger_bytes != ledger_bytes
        or state_and_ledger.neuron_reset_generation_ledger != initial.ledger
    ):
        raise RuntimeError("native next parameter/state/ledger publication is not one transaction")
    return {
        "next_parameters": parameter_payload,
        "next_optimizer_state_tensorpack": state.payloads.state_tensorpack_bytes,
        "next_optimizer_state": state.payloads.descriptor_bytes,
        "next_neuron_reset_ledger": state.payloads.neuron_reset_generation_ledger_bytes,
    }
