"""JAX-owned authentication of real optimizer captures for checking-only DTO adaptation."""

import hashlib
from types import MappingProxyType

import numpy as np
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    decode_neuron_reset_generation_ledger,
)
from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    PayloadIdentity,
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.optimizer.state_persistence.state_records import (
    OptimizerStepResult,
    optimizer_state_from_records,
)
from kamerton_python_shared.optimizer.checkpoint.records import OptimizerStateArtifactPayloads
from kamerton_python_shared.selftest.optimizer_comparison import JudgedOptimizerCapture

from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.engine.parameters.state import EngineStateArtifact
from kamerton_jax.optimizer.persistence_codec import snapshot_identity, snapshot_payloads

from .._ordinary_graph import tensor_records
from .._state_inputs import _state_records
from .selftest_optimizer_inputs import require_optimizer_identity, retained_parameter_identity


def authenticated_optimizer_capture(
    configuration: ConfigurationRecord,
    parameters: bytes,
    parameter_identity: EngineStateArtifact,
    state: OptimizerStateArtifactPayloads,
    descriptor_identity: PayloadIdentity,
) -> JudgedOptimizerCapture:
    """Re-authenticate content/epoch/members; never call canonical create/apply/load."""
    state = snapshot_payloads(state)
    descriptor_identity = snapshot_identity(descriptor_identity)
    if type(parameter_identity) is not EngineStateArtifact or type(parameters) is not bytes:
        raise ValueError("selftest parameter capture differs from actual byte identity")
    if (
        retained_parameter_identity(
            configuration, parameters, parameter_identity.parameter_generation_id
        )
        != parameter_identity
    ):
        raise ValueError("selftest parameter capture differs from actual byte identity")
    descriptor = decode_optimizer_state_artifact(
        state.descriptor_bytes,
        expected_byte_count=descriptor_identity.byte_count,
        expected_sha256=descriptor_identity.sha256,
    )
    require_optimizer_identity(configuration, descriptor)
    if (
        descriptor.parameter_generation_id != parameter_identity.parameter_generation_id
        or descriptor.state_tensorpack != payload_identity(state.state_tensorpack_bytes)
        or descriptor.neuron_reset_generation_ledger
        != payload_identity(state.neuron_reset_generation_ledger_bytes)
    ):
        raise ValueError("optimizer capture does not bind the actual parameter epoch/state/ledger")
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise ValueError("selftest optimizer state needs the actual optimizer configuration")
    plan = plan_parameter_shapes(configuration.model_configuration)
    decode_neuron_reset_generation_ledger(plan, state.neuron_reset_generation_ledger_bytes)
    records = _state_records(
        configuration, state.state_tensorpack_bytes, descriptor.state_tensorpack.sha256
    )
    parameter_records = tensor_records(parameters, hashlib.sha256(parameters).hexdigest())
    by_name = {row.name: row for row in parameter_records}
    immutable = MappingProxyType(
        {
            row.name.canonical_name: np.frombuffer(
                by_name[row.name.canonical_name].payload, dtype="<f4"
            ).reshape(row.shape.dimensions)
            for row in plan
        }
    )
    checking_state = optimizer_state_from_records(
        plan,
        records,
        optimizer_variant=optimizer.optimizer_variant,
        parameter_generation_id=parameter_identity.parameter_generation_id,
    )
    return JudgedOptimizerCapture(
        OptimizerStepResult(parameter_registry=immutable, optimizer_state=checking_state),
        parameter_identity.parameter_generation_id,
        parameter_identity.parameter_fingerprint,
    )
