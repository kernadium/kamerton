"""Storage-only state loading and native Triton reset composition for one reset-neurons request."""

from dataclasses import dataclass

from kamerton_canonical.optimizer.state_persistence.state_artifact import payload_identity

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)

from ._reset_admission import ResetAdmission
from ._reset_inputs import ResetInputs
from .optimizer_reset import OptimizerResetPublication, compose_optimizer_reset


@dataclass(frozen=True, slots=True)
class NativeResetPublication:
    """The native reset result and its privately serialized matching state, not yet committed."""

    result: OptimizerResetPublication
    parameter_payload: bytes
    parameter_artifact: engine.EngineStateArtifact
    state_dump: optimizer.OptimizerStateDump


def execute_native_reset(admission: ResetAdmission, inputs: ResetInputs) -> NativeResetPublication:
    """Upload the authenticated state, apply exactly one reset action and capture the result."""

    configuration = admission.configuration
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    parameters = engine.load_state(
        configuration, inputs.payloads["parameters"], inputs.state.parameters, device
    ).parameters
    operations = TorchOptimizerDeviceOperations()
    current = optimizer.load_state(
        configuration,
        ParameterRegistrySource(parameters),
        inputs.state.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
        operations,
    )
    result = compose_optimizer_reset(
        configuration, parameters, current, inputs.reset_request, authority=inputs.authority
    )
    parameter_payload, parameter_artifact = engine.capture_state(configuration, result.parameters)
    state_dump = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(result.parameters),
        result.state_and_ledger,
        operations,
    )
    return NativeResetPublication(result, parameter_payload, parameter_artifact, state_dump)


__all__ = ["NativeResetPublication", "execute_native_reset"]
