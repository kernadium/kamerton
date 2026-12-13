"""Resident JAX training composition and exact complete next-state capture."""

from dataclasses import dataclass
from io import BytesIO

from kamerton_canonical.optimizer.state_persistence.state_artifact import payload_identity
from kamerton_canonical.tensorpack import encode_tensor_records

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.engine._materialization_capacity import require_device_capacity
from kamerton_jax.engine._tensor_record import output_record
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    require_jax_grad_configuration,
)
from kamerton_jax.engine.program_owner import ProgramOwner

from .._artifact_budgets import artifact_budget, parameter_budget
from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_graph import backward_payloads, bind_record
from ._ordinary_update_capture import capture_update_state
from ._training_inputs import TrainingBatch, TrainingInputs
from .optimizer_state import compose_optimizer_state_load
from .training_step import TrainingStepRequest, TrainingStepResult, compose_training_step


@dataclass(frozen=True, slots=True)
class ResidentTrainingState:
    anchor: TensorView
    parameters: engine.ParameterRegistry
    state: optimizer.OptimizerStateAndLedger
    programs: ProgramOwner


def load_training_state(
    admission: OrdinaryAdmission, inputs: TrainingInputs
) -> ResidentTrainingState:
    configuration = admission.configuration
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        BytesIO(inputs.payloads["parameters"]),
        inputs.state.parameters,
        anchor,
        resource_budget=parameter_budget(configuration),
    ).parameters
    require_device_capacity(
        anchor,
        parameter_budget(configuration).maximum_total_payload_byte_count
        + artifact_budget(
            configuration, "optimizer_state_tensorpack"
        ).maximum_total_payload_byte_count,
        "resident parameters and optimizer state",
    )
    state = compose_optimizer_state_load(
        configuration,
        parameters,
        inputs.state.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
    )
    return ResidentTrainingState(anchor, parameters, state, ProgramOwner())


def execute_resident_training(
    admission: OrdinaryAdmission,
    inputs: TrainingInputs,
    resident: ResidentTrainingState,
    batch: TrainingBatch,
) -> TrainingStepResult:
    require_jax_grad_configuration(admission.configuration)
    return compose_training_step(
        TrainingStepRequest(
            configuration=admission.configuration,
            parameters=resident.parameters,
            optimizer_state=resident.state.optimizer_state,
            input_tensor=bind_record(resident.anchor, batch.input_tensor),
            target=bind_record(resident.anchor, batch.target),
            batch_identity=batch.batch_identity,
            freeze_selection=inputs.freeze_selection,
            programs=resident.programs,
        )
    )


def capture_resident_state(
    admission: OrdinaryAdmission,
    inputs: TrainingInputs,
    resident: ResidentTrainingState,
    *,
    step_count: int,
) -> dict[str, bytes]:
    """Capture exact matching resident parameters, descriptor/state and unchanged reset ledger."""
    return capture_update_state(
        admission.configuration,
        inputs.state,
        inputs.payloads["neuron_reset_ledger"],
        (resident.parameters, resident.state),
        inputs.update_count + step_count,
    )


def capture_training_state(
    admission: OrdinaryAdmission,
    inputs: TrainingInputs,
    resident: ResidentTrainingState,
    result: TrainingStepResult,
) -> dict[str, bytes]:
    """Capture exact matching parameters, descriptor/state and unchanged reset ledger."""
    next_resident = ResidentTrainingState(
        resident.anchor,
        result.parameters,
        optimizer.OptimizerStateAndLedger(
            optimizer_state=result.optimizer_state,
            neuron_reset_generation_ledger=resident.state.neuron_reset_generation_ledger,
        ),
        resident.programs,
    )
    return capture_resident_state(admission, inputs, next_resident, step_count=len(inputs.batches))


def capture_training_graph(
    admission: OrdinaryAdmission, inputs: TrainingInputs, result: TrainingStepResult
) -> dict[str, bytes]:
    configuration = admission.configuration
    workload = require_graph_workload(configuration, loss_required=True)
    payloads = backward_payloads(
        configuration,
        result,
        inputs.state.parameters.parameter_generation_id,
        inputs.batches[0].batch_identity,
    )
    dtype = ElementDataType(configuration.execution_configuration.storage_dtype)
    payloads["output"] = encode_tensor_records(
        (
            output_record(
                "output",
                result.output,
                (workload.batch_size, configuration.model_configuration.output_width),
                dtype,
            ),
        ),
        artifact_budget(configuration, "output"),
    )
    return payloads
