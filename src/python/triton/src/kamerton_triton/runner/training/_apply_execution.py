"""Storage-only gradient restoration followed by the existing resident optimizer transaction."""

import struct

from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_python_shared.training.apply_execution import AppliedPayloads

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.tensorpack import read_tensor_pack

from .._artifact_budgets import optimizer_budget
from .._ordinary_admission import ForwardAdmission
from ._apply_inputs import ApplyInputs
from .optimizer_step import compose_optimizer_step


def execute_apply(admission: ForwardAdmission, inputs: ApplyInputs) -> AppliedPayloads:
    configuration = admission.configuration
    anchor = forward_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        inputs.payloads["parameters"],
        inputs.state.parameters,
        engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations()),
    ).parameters
    operations = TorchOptimizerDeviceOperations()
    loaded = optimizer.load_state(
        configuration,
        ParameterRegistrySource(parameters),
        inputs.state.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
        operations,
    )
    by_name = {item.name: item for item in inputs.gradients.records}
    gradients = engine.GradientRegistry.restore(
        parameters,
        tuple(
            (
                item.name.canonical_name,
                forward_runtime.bind_source_record(
                    anchor,
                    by_name[item.name.canonical_name].shape,
                    by_name[item.name.canonical_name].element_data_type,
                    by_name[item.name.canonical_name].payload,
                ),
            )
            for item in parameters
        ),
        configuration.configuration_sha256,
        KernelExecutionScope(inputs.gradients.batch_identity, parameters.parameter_generation_id),
    )
    next_parameters, next_state = compose_optimizer_step(
        configuration,
        parameters,
        gradients,
        loaded.optimizer_state,
        freeze_selection=inputs.freeze_selection,
    )
    parameter_bytes, artifact = engine.capture_state(configuration, next_parameters)
    dumped = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(next_parameters),
        optimizer.OptimizerStateAndLedger(
            optimizer_state=next_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
        operations,
    )
    payloads = {
        "next_parameters": parameter_bytes,
        "next_optimizer_state": dumped.payloads.descriptor_bytes,
        "next_optimizer_state_tensorpack": dumped.payloads.state_tensorpack_bytes,
        "next_neuron_reset_ledger": dumped.payloads.neuron_reset_generation_ledger_bytes,
    }
    _require_publication(admission, inputs, artifact, payloads, next_state)
    return AppliedPayloads(
        payloads, artifact.parameter_generation_id, next_state.cohort_ages.update_count
    )


def _require_publication(
    admission: ForwardAdmission,
    inputs: ApplyInputs,
    artifact: engine.EngineStateArtifact,
    payloads: dict[str, bytes],
    state: optimizer.OptimizerState,
) -> None:
    observed = engine.authenticate_graph_parameters(
        admission.configuration, payloads["next_parameters"], artifact.sha256
    )
    descriptor = decode_optimizer_state_artifact(
        payloads["next_optimizer_state"],
        expected_byte_count=len(payloads["next_optimizer_state"]),
        expected_sha256=payload_identity(payloads["next_optimizer_state"]).sha256,
    )
    records = read_tensor_pack(
        payloads["next_optimizer_state_tensorpack"],
        descriptor.state_tensorpack.sha256,
        optimizer_budget(admission.configuration),
    )
    count = struct.unpack("<Q", records.find("optimizer_state.update_count").payload)[0]
    if (
        artifact.byte_count != observed.byte_count
        or artifact.parameter_fingerprint != observed.parameter_fingerprint
        or artifact.parameter_generation_id != descriptor.parameter_generation_id
        or artifact.parameter_generation_id != state.parameter_generation_id
        or artifact.parameter_generation_id
        in (artifact.parameter_fingerprint, inputs.state.parameters.parameter_generation_id)
        or descriptor.configuration_sha256 != admission.configuration.configuration_sha256
        or descriptor.state_tensorpack
        != payload_identity(payloads["next_optimizer_state_tensorpack"])
        or descriptor.neuron_reset_generation_ledger
        != payload_identity(payloads["next_neuron_reset_ledger"])
        or payloads["next_neuron_reset_ledger"] != inputs.payloads["neuron_reset_ledger"]
        or count != inputs.update_count + 1
        or count != state.cohort_ages.update_count
    ):
        raise RuntimeError("optimizer next-state publication is not one complete fresh transaction")
