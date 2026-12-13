"""Storage-only state loading and real native graph/optimizer train-step composition."""

from dataclasses import dataclass

from kamerton_canonical.optimizer.state_persistence.state_artifact import payload_identity

from kamerton_triton import engine, optimizer
from kamerton_triton._internal import forward_runtime
from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)

from .._materialization_admission import require_materialization_capacity
from ._train_admission import TrainingAdmission
from ._train_inputs import TrainingInputs
from .training_step import TrainingStepRequest, TrainingStepResult, compose_training_step


@dataclass(frozen=True, slots=True)
class ResidentTrainingPublication:
    """Privately serialized matching resident state, without retaining intermediate gradients."""

    parameters: engine.ParameterRegistry
    optimizer_state: optimizer.OptimizerState
    parameter_payload: bytes
    parameter_artifact: engine.EngineStateArtifact
    state_dump: optimizer.OptimizerStateDump


@dataclass(frozen=True, slots=True)
class NativeTrainingPublication:
    """Native results and privately serialized matching state, not committed output files."""

    result: TrainingStepResult
    parameter_payload: bytes
    parameter_artifact: engine.EngineStateArtifact
    state_dump: optimizer.OptimizerStateDump

    @property
    def parameters(self) -> engine.ParameterRegistry:
        return self.result.parameters

    @property
    def optimizer_state(self) -> optimizer.OptimizerState:
        return self.result.optimizer_state


@dataclass(frozen=True, slots=True)
class ResidentTrainingState:
    """Authenticated working state, uploaded once and retained between native steps."""

    device: engine.EngineDevice
    parameters: engine.ParameterRegistry
    state: optimizer.OptimizerStateAndLedger


def load_training_state(
    admission: TrainingAdmission, inputs: TrainingInputs
) -> ResidentTrainingState:
    """Upload the authenticated initial parameter and optimizer payloads exactly once."""

    configuration = admission.configuration
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    require_materialization_capacity(configuration, device, initialization=False)
    parameters = engine.load_state(
        configuration, inputs.payloads["parameters"], inputs.parameters, device
    ).parameters
    operations = TorchOptimizerDeviceOperations()
    state = optimizer.load_state(
        configuration,
        ParameterRegistrySource(parameters),
        inputs.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
        operations,
    )
    return ResidentTrainingState(device, parameters, state)


def execute_resident_training(
    admission: TrainingAdmission, inputs: TrainingInputs, resident: ResidentTrainingState
) -> TrainingStepResult:
    """Advance resident state using only the current batch's input and target uploads."""

    return compose_training_step(
        TrainingStepRequest(
            configuration=admission.configuration,
            parameters=resident.parameters,
            optimizer_state=resident.state.optimizer_state,
            input_tensor=forward_runtime.bind_source_record(
                resident.device.anchor,
                inputs.input_tensor.shape,
                inputs.input_tensor.element_data_type,
                inputs.input_tensor.payload,
            ),
            target=forward_runtime.bind_source_record(
                resident.device.anchor,
                inputs.target.shape,
                inputs.target.element_data_type,
                inputs.target.payload,
            ),
            batch_identity=inputs.batch_identity,
            freeze_selection=inputs.freeze_selection,
        )
    )


def capture_resident_state(
    admission: TrainingAdmission,
    inputs: TrainingInputs,
    resident: ResidentTrainingState,
    *,
    step_count: int = 1,
) -> ResidentTrainingPublication:
    """Capture only the final resident state; the original ledger remains authenticated."""

    configuration = admission.configuration
    parameter_payload, parameter_artifact = engine.capture_state(configuration, resident.parameters)
    state_dump = optimizer.dump_state(
        configuration,
        ParameterRegistrySource(resident.parameters),
        resident.state,
        TorchOptimizerDeviceOperations(),
    )
    if (
        resident.state.optimizer_state.cohort_ages.update_count != inputs.update_count + step_count
        or parameter_artifact.parameter_generation_id == inputs.parameters.parameter_generation_id
        or resident.state.neuron_reset_generation_ledger != inputs.ledger
    ):
        raise RuntimeError("native train-step did not produce one complete fresh transaction")
    return ResidentTrainingPublication(
        resident.parameters,
        resident.state.optimizer_state,
        parameter_payload,
        parameter_artifact,
        state_dump,
    )


def capture_training_state(
    admission: TrainingAdmission,
    inputs: TrainingInputs,
    resident: ResidentTrainingState,
    result: TrainingStepResult,
) -> NativeTrainingPublication:
    """Capture only the final native state; the original ledger remains authenticated."""

    next_resident = ResidentTrainingState(
        resident.device,
        result.parameters,
        optimizer.OptimizerStateAndLedger(
            optimizer_state=result.optimizer_state,
            neuron_reset_generation_ledger=resident.state.neuron_reset_generation_ledger,
        ),
    )
    captured = capture_resident_state(admission, inputs, next_resident, step_count=1)
    return NativeTrainingPublication(
        result, captured.parameter_payload, captured.parameter_artifact, captured.state_dump
    )


def execute_native_training(
    admission: TrainingAdmission, inputs: TrainingInputs
) -> NativeTrainingPublication:
    """Run the ordinary single-step path through the same resident transaction owners."""

    resident = load_training_state(admission, inputs)
    result = execute_resident_training(admission, inputs, resident)
    return capture_training_state(admission, inputs, resident, result)
