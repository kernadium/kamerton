"""One JAX-owned reset transaction with complete state/event capture and report last."""

import hashlib
from io import BytesIO
from pathlib import Path

from kamerton_canonical.optimizer.state_persistence.state_artifact import (
    decode_optimizer_state_artifact,
    payload_identity,
)
from kamerton_canonical.runner.protocol.report_records import EngineReport
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.optimizer.reset.values import (
    ResetEventSourceJoin,
    reset_event_matches_transaction,
)
from kamerton_python_shared.runner.report_projection import (
    NativeReportBindings,
    execute_captured_request,
)
from kamerton_python_shared.training.reset_execution import ResetExecutionBindings

from kamerton_jax import engine, optimizer
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import serialize_configuration
from kamerton_jax.engine.parameters.graph_parameters import authenticate_graph_parameters

from .._artifact_budgets import artifact_budget, parameter_budget
from .._ordinary_admission import (
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from .._ordinary_artifacts import declared_artifacts
from .._ordinary_errors import invalid
from .._ordinary_graph import tensor_records
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .._ordinary_state_capture import capture_parameter_state
from .._ordinary_state_roles import RESET_INPUT_FORMATS, RESET_OUTPUT_FORMATS
from .._producer_identity import ProducerFacts, producer_facts
from ..training.optimizer_state import compose_optimizer_state_dump, compose_optimizer_state_load
from ._reset_inputs import ResetInputs, authenticate_reset_inputs
from .optimizer_reset import OptimizerResetPublication, compose_optimizer_reset


def _admit_reset(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication
) -> OrdinaryAdmission:
    configuration = admit_configuration(request, "reset-neurons")
    if (
        configuration.optimizer_configuration is None
        or configuration.workload_configuration is not None
    ):
        raise invalid("reset-neurons requires an explicit optimizer and no workload")
    names = tuple(item.name for item in request.inputs)
    if (
        len(set(names)) != len(names)
        or not RESET_INPUT_FORMATS.keys() <= set(names)
        or set(names) - RESET_INPUT_FORMATS.keys() - {"parameter_state_report", "last_reset_event"}
    ):
        raise invalid(
            "reset-neurons requires its six state/selection inputs and conditional history"
        )
    return OrdinaryAdmission(
        configuration, admit_outputs(request, directory, publication, RESET_OUTPUT_FORMATS)
    )


def _capture_reset(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    inputs: ResetInputs,
    result: OptimizerResetPublication,
) -> dict[str, bytes]:
    configuration = admission.configuration
    parameter_payload, artifact = capture_parameter_state(
        configuration, result.parameters, parameter_budget(configuration)
    )
    observed = authenticate_graph_parameters(
        configuration, parameter_payload, artifact.sha256, parameter_budget(configuration)
    )
    state = compose_optimizer_state_dump(configuration, result.parameters, result.state_and_ledger)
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
    ledger = state.payloads.neuron_reset_generation_ledger_bytes
    event, generation = result.event, result.event.post_parameter_generation_id
    incoming = inputs.state.descriptor.parameter_generation_id
    if (
        observed.parameter_fingerprint != artifact.parameter_fingerprint
        or observed.byte_count != artifact.byte_count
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
        or descriptor.configuration_sha256
        != hashlib.sha256(serialize_configuration(configuration)).hexdigest()
        or descriptor.state_tensorpack != payload_identity(state.payloads.state_tensorpack_bytes)
        or descriptor.neuron_reset_generation_ledger != payload_identity(ledger)
        or next(item.payload for item in records if item.name == "optimizer_state.update_count")
        != next(
            item.payload
            for item in inputs.state.records
            if item.name == "optimizer_state.update_count"
        )
    ):
        raise RuntimeError("native reset parameter/state/ledger/event are not one transaction")
    return {
        "next_parameters": parameter_payload,
        "next_optimizer_state_tensorpack": state.payloads.state_tensorpack_bytes,
        "next_optimizer_state": state.payloads.descriptor_bytes,
        "next_neuron_reset_ledger": ledger,
        "neuron_reset_event": result.event_payload,
    }


def _execute_reset(
    request: ParsedRequest, admission: OrdinaryAdmission, inputs: ResetInputs
) -> dict[str, bytes]:
    configuration = admission.configuration
    parameters = engine.load_state(
        configuration,
        BytesIO(inputs.payloads["parameters"]),
        inputs.state.parameters,
        ordinary_runtime.create_device_anchor(),
        resource_budget=parameter_budget(configuration),
    ).parameters
    loaded = compose_optimizer_state_load(
        configuration,
        parameters,
        inputs.state.optimizer_payloads,
        payload_identity(inputs.payloads["optimizer_state"]),
    )
    result = compose_optimizer_reset(
        configuration,
        parameters,
        optimizer.OptimizerStateAndLedger(
            optimizer_state=loaded.optimizer_state,
            neuron_reset_generation_ledger=loaded.neuron_reset_generation_ledger,
        ),
        inputs.reset_request,
        initialization_record=inputs.state.initialization,
    )
    return _capture_reset(request, admission, inputs, result)


def execute_ordinary_reset(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Authenticate every artifact/selection/state/PRNG join, then reset exactly once."""
    bindings = ResetExecutionBindings[
        OrdinaryAdmission, ResetInputs, ProducerFacts, OrdinaryPublication
    ](
        admit=_admit_reset,
        inputs=authenticate_reset_inputs,
        capture_native=lambda request, admission, inputs: declared_artifacts(
            request,
            admission,
            _execute_reset(request, admission, inputs),
        ),
        source_configuration=lambda inputs: inputs.state.descriptor.configuration_sha256,
        recheck_producer=producer_facts,
    )
    return execute_captured_request(
        payload,
        directory,
        report_path,
        bindings.capture,
        NativeReportBindings(OrdinaryPublication, ordinary_report, classify_failure),
    )
