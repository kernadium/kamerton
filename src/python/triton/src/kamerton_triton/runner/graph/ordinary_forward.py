"""Ordinary graph execution with optional authenticated persisted parameter-generation authority."""

import hashlib
from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)
from kamerton_python_shared.runner.record_projection import project_captured_gradient_snapshot

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine import (
    backward,
)
from kamerton_triton.tensorpack import encode

from .._artifact_budgets import artifact_budget
from .._ordinary_admission import (
    FORWARD_CONTROL_ROLE,
    ForwardAdmission,
    admit_backward,
    admit_forward,
)
from .._ordinary_execution import (
    _authenticate_inputs,
    _bind_record,
    _classify,
    _declared_artifacts,
    _ForwardInputs,
    _phase_snapshot_report,
    _report,
    backward_payloads,
    output_record,
)
from .._ordinary_publication import ForwardPublication
from .._producer_identity import producer_facts
from .._transaction_identity import phase_snapshot_identity, source_transaction_identity
from ._forward_sequence import execute_forward_sequence
from .ordinary_cache_forward import execute_cached_forward


def _execute_native(
    admission: ForwardAdmission, inputs: _ForwardInputs, batch_identity: str
) -> engine.PredictionResult:
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    parameters = engine.load_state(
        admission.configuration, inputs.parameters, inputs.parameter_artifact, device
    ).parameters
    return engine.predict(
        admission.configuration,
        parameters,
        _bind_record(anchor, inputs.input_tensor),
        target=None if inputs.target is None else _bind_record(anchor, inputs.target),
        batch_identity=batch_identity,
    )


def _outputs(
    request: ParsedRequest, admission: ForwardAdmission, result: engine.PredictionResult
) -> tuple[dict[Path, bytes], tuple[RequestArtifactReference, ...]]:
    if type(result) is not engine.PredictionResult:
        raise ValueError("ordinary forward requires an exact engine PredictionResult")
    configuration = admission.configuration
    workload = configuration.require_workload()
    if (result.loss is not None) != any(item.name == "loss" for item in request.expected_outputs):
        raise ValueError("native loss presence differs from the request")
    compute_dtype = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    output_shape = (workload.batch_size, configuration.model_configuration.output_width)
    artifacts: dict[Path, bytes] = {}
    references: list[RequestArtifactReference] = []
    for declaration, destination in zip(
        request.expected_outputs, admission.destinations, strict=True
    ):
        view = result.output if declaration.name == "output" else result.loss
        assert view is not None
        expected = (
            (output_shape, compute_dtype)
            if declaration.name == "output"
            else ((), ElementDataType.FP32)
        )
        payload = encode(
            (output_record(declaration.name, view, expected),),
            artifact_budget(configuration, declaration.name),
        )
        artifacts[destination] = payload
        references.append(
            RequestArtifactReference(
                name=declaration.name,
                contract_id=declaration.contract_id,
                media_type=declaration.media_type,
                path=declaration.path,
                byte_count=str(len(payload)),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    return artifacts, tuple(references)


def execute_ordinary_forward(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Execute one parsed request, authenticate all inputs, and commit its report last.

    Malformed envelopes and unusable report destinations raise before a valid
    report can exist. No successful return is possible without its committed report.
    """

    request = parse_request(payload)
    if any(item.name == "activation_cache" for item in request.expected_outputs):
        return execute_cached_forward(request, request_directory, report_path)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_forward(request, directory, publication)
        if any(
            item.name == FORWARD_CONTROL_ROLE or item.name.startswith("step_")
            for item in request.inputs
        ):
            result = execute_forward_sequence(request, admission, directory)
        else:
            inputs = _authenticate_inputs(request, admission, directory)
            result = _execute_native(admission, inputs, "forward_" + request.request_sha256)
        return publish_prediction(request, admission, result, publication)
    # PROTOCOL-001 operation_failure.report_first_exit_rule: once the report destination is
    # pinned, every Exception becomes a classified report; only BaseException escapes.
    except Exception as error:
        report = _report(request, (), _classify(error))
        publication.publish({}, serialize_report(report))
        return report


def publish_prediction(
    request: ParsedRequest,
    admission: ForwardAdmission,
    result: engine.PredictionResult,
    publication: ForwardPublication,
) -> EngineReport:
    """Publish an ordinary prediction result through the same native output codec."""
    artifacts, outputs = _outputs(request, admission, result)
    report = _report(request, outputs, None)
    publication.publish(artifacts, serialize_report(report))
    return report


def _execute_native_backward(
    admission: ForwardAdmission, inputs: _ForwardInputs, batch_identity: str
) -> engine.BackwardResult:
    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    configuration = admission.configuration
    parameters = engine.load_state(
        configuration, inputs.parameters, inputs.parameter_artifact, device
    ).parameters
    assert inputs.target is not None
    forward_result = engine.forward(
        configuration,
        parameters,
        _bind_record(anchor, inputs.input_tensor),
        batch_identity=batch_identity,
    )
    return backward(configuration, parameters, forward_result, _bind_record(anchor, inputs.target))


def execute_ordinary_backward(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Run forward and backward privately on the authenticated parameter generation.

    Parameters without a producer report are a graph-only capture under the byte-fingerprint
    convention, so the gradient snapshot claims no training generation (PROTOCOL-001
    parameter_generation_authority.graph_consumers). The report is committed last.
    """

    request = parse_request(payload)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_backward(request, directory, publication)
        inputs = _authenticate_inputs(request, admission, directory)
        references = {reference.name: reference for reference in request.inputs}
        batch_identity = source_transaction_identity(references["input"], references["target"])
        facts = producer_facts()
        result = _execute_native_backward(admission, inputs, batch_identity)
        payloads = backward_payloads(
            admission.configuration,
            result,
            inputs.parameter_artifact.parameter_generation_id,
            batch_identity,
        )
        artifacts, outputs = _declared_artifacts(request, admission, payloads)
        gradient = next(item for item in outputs if item.name == "gradient_snapshot")
        snapshot = project_captured_gradient_snapshot(
            request,
            (gradient, payloads["gradient_snapshot"]),
            (admission.configuration, facts, inputs.parameter_artifact),
            phase_snapshot_identity,
        )
        if producer_facts() != facts:
            raise RuntimeError("producer source/runtime changed during execution")
        report = _phase_snapshot_report(request, outputs, snapshot)
        publication.publish(artifacts, serialize_report(report))
        return report
    # PROTOCOL-001 operation_failure.report_first_exit_rule: once the report destination is
    # pinned, every Exception becomes a classified report; only BaseException escapes.
    except Exception as error:
        report = _report(request, (), _classify(error))
        publication.publish({}, serialize_report(report))
        return report


__all__ = [
    "execute_ordinary_backward",
    "execute_ordinary_forward",
]
