"""Isolated JAX optimizer apply with producer-bound gradients and atomic complete state output."""

from io import BytesIO
from pathlib import Path

from kamerton_canonical.optimizer.state_persistence.state_artifact import payload_identity
from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.apply_execution import (
    AppliedPayloads,
    ApplyExecutionBindings,
)

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.engine.parameters.gradient_persistence import restore_gradient_records
from kamerton_jax.optimizer.state import state_tensor_views

from .._artifact_budgets import parameter_budget
from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_artifacts import declared_artifacts
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .._producer_identity import ProducerFacts, producer_facts
from ._apply_admission import admit_apply
from ._apply_inputs import ApplyInputs, authenticate_apply_inputs
from ._ordinary_update_capture import capture_update_state
from .optimizer_state import compose_optimizer_state_load
from .optimizer_step import compose_optimizer_step


def _execute_apply(admission: OrdinaryAdmission, inputs: ApplyInputs) -> AppliedPayloads:
    """Restore authenticated storage only, then execute the existing native optimizer owner."""
    configuration = admission.configuration
    anchor = ordinary_runtime.create_device_anchor()
    parameters = engine.load_state(
        configuration,
        BytesIO(inputs.payloads["parameters"]),
        inputs.state.parameters,
        anchor,
        resource_budget=parameter_budget(configuration),
    ).parameters
    loaded = compose_optimizer_state_load(
        configuration,
        parameters,
        inputs.state.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
    )
    gradients = restore_gradient_records(
        configuration,
        parameters,
        inputs.gradients.records,
        batch_identity=inputs.gradients.batch_identity,
        borrowed_views=state_tensor_views(loaded.optimizer_state),
    )
    next_parameters, next_state = compose_optimizer_step(
        configuration,
        parameters,
        gradients,
        loaded.optimizer_state,
        freeze_selection=inputs.freeze_selection,
    )
    payloads = capture_update_state(
        configuration,
        inputs.state,
        inputs.payloads["neuron_reset_ledger"],
        (
            next_parameters,
            optimizer.OptimizerStateAndLedger(
                optimizer_state=next_state,
                neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
            ),
        ),
        inputs.update_count + 1,
    )
    return AppliedPayloads(
        payloads, next_parameters.parameter_generation_id, inputs.update_count + 1
    )


def execute_ordinary_apply_optimizer(
    payload: bytes, directory: Path, report_path: Path
) -> EngineReport:
    """Authenticate full gradient/state/configuration/build joins before any device allocation."""
    bindings = ApplyExecutionBindings[
        OrdinaryAdmission, ApplyInputs, ProducerFacts, OrdinaryPublication
    ](
        admit=admit_apply,
        facts=producer_facts,
        inputs=authenticate_apply_inputs,
        execute=_execute_apply,
        artifacts=declared_artifacts,
        producer_changed="producer source/runtime changed during isolated optimizer apply",
    )
    return execute_captured_request(
        payload,
        directory,
        report_path,
        bindings.capture,
        NativeReportBindings(OrdinaryPublication, ordinary_report, classify_failure),
    )
