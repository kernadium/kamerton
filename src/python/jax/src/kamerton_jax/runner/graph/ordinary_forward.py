"""Owned current ordinary forward/backward execution with report-last publication."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
    parse_request,
)
from kamerton_canonical.tensorpack import encode_tensor_records
from kamerton_python_shared.runner.record_projection import project_captured_gradient_snapshot

from kamerton_jax import engine
from kamerton_jax._internal import ordinary_runtime
from kamerton_jax.configuration import ConfigurationRecord, serialize_configuration
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.engine._tensor_record import output_record
from kamerton_jax.engine.cache.cache_persistence import capture_cache_records
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    backward_with_jax_grad,
    require_jax_grad_configuration,
)
from kamerton_jax.engine.prediction._prediction_forward import prediction_forward
from kamerton_jax.engine.prediction._prediction_loss import prediction_loss
from kamerton_jax.tensorpack import TensorDType, TensorRecord

from .._artifact_budgets import artifact_budget, parameter_budget
from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_artifacts import declared_artifacts
from .._ordinary_graph import (
    admit_graph,
    authenticate_graph_inputs,
    backward_payloads,
    bind_record,
)
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .._producer_identity import ProducerFacts, producer_facts
from .._transaction_identity import phase_snapshot_identity, source_transaction_identity
from .forward_sequence_execution import execute_forward_sequence


def _prediction_payloads(
    configuration: ConfigurationRecord, output: TensorView, target: TensorView | None
) -> dict[str, bytes]:
    """Capture the native prediction and optional loss into the existing exact records."""

    workload = require_graph_workload(configuration, loss_required=False)
    payloads = {
        "output": encode_tensor_records(
            (
                output_record(
                    "output",
                    output,
                    (workload.batch_size, configuration.model_configuration.output_width),
                    ElementDataType(configuration.execution_configuration.storage_dtype),
                ),
            ),
            artifact_budget(configuration, "output"),
        )
    }
    if target is not None:
        payloads["loss"] = encode_tensor_records(
            (
                output_record(
                    "loss",
                    prediction_loss(configuration, output, target),
                    (),
                    ElementDataType.FP32,
                ),
            ),
            artifact_budget(configuration, "loss"),
        )
    return payloads


def _cache_payload(
    configuration: ConfigurationRecord,
    parameters: engine.ParameterRegistry,
    cache: engine.ActivationCache,
) -> bytes:
    """Capture native cache records and their original configuration bytes."""

    records = capture_cache_records(configuration, parameters, cache)
    metadata = serialize_configuration(configuration)
    return encode_tensor_records(
        (
            *records,
            TensorRecord(
                name="activation_cache.configuration",
                dtype=TensorDType.UINT8,
                shape=(len(metadata),),
                payload=metadata,
            ),
        ),
        artifact_budget(configuration, "activation_cache"),
    )


def _report_with_snapshot(
    request: ParsedRequest,
    configuration: ConfigurationRecord,
    parameters: engine.EngineStateArtifact,
    facts: ProducerFacts,
    captured: tuple[EngineReport, tuple[RequestArtifactReference, ...], dict[str, bytes], bool],
) -> EngineReport:
    """Bind the actual cache/gradient capture to its unchanged native producer report."""

    report, outputs, payloads, cached = captured
    role = "activation_cache" if cached else "gradient_snapshot"
    reference = next(item for item in outputs if item.name == role)
    snapshot = (
        phase_snapshot_identity(
            (request, request.verb, request.inputs),
            configuration,
            facts,
            parameters,
            (reference, payloads[role]),
        )
        if cached
        else project_captured_gradient_snapshot(
            request,
            (reference, payloads[role]),
            (configuration, facts, parameters),
            phase_snapshot_identity,
        )
    )
    if producer_facts() != facts:
        raise RuntimeError("producer source/runtime changed during graph execution")
    return replace(
        report,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [snapshot],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )


def _batch_identity(request: ParsedRequest, has_target: bool) -> str:
    """Project the admitted supervised transaction or unlabelled forward identity."""
    references = {item.name: item for item in request.inputs}
    return (
        source_transaction_identity(references["input"], references["target"])
        if has_target
        else "forward_" + request.request_sha256
    )


def publish_prediction(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    output: TensorView,
    publication: OrdinaryPublication,
) -> EngineReport:
    """Publish the ordinary output-only prediction result through its existing transaction."""
    payloads = _prediction_payloads(admission.configuration, output, None)
    artifacts, outputs = declared_artifacts(request, admission, payloads)
    report = ordinary_report(request, outputs, None)
    publication.publish(artifacts, serialize_report(report))
    return report


def _execute(payload: bytes, directory: Path, report_path: Path, verb: str) -> EngineReport:
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_graph(request, directory, publication, verb)
        if any(source.name == "forward_sequence_control" for source in request.inputs):
            output = execute_forward_sequence(request, admission, directory)
            return publish_prediction(request, admission, output, publication)
        inputs = authenticate_graph_inputs(request, admission, directory)
        configuration = admission.configuration
        batch_identity = _batch_identity(request, inputs.target is not None)
        cached = any(item.name == "activation_cache" for item in request.expected_outputs)
        facts = producer_facts() if verb == "backward" or cached else None
        anchor = ordinary_runtime.create_device_anchor()
        parameters = engine.load_state(
            configuration,
            BytesIO(inputs.parameters),
            inputs.parameter_artifact,
            anchor,
            resource_budget=parameter_budget(configuration),
        ).parameters
        result = (
            engine.forward(
                configuration,
                parameters,
                bind_record(anchor, inputs.input_tensor),
                batch_identity=batch_identity,
            )
            if verb == "backward" or cached
            else None
        )
        output = (
            result.output
            if result is not None
            else prediction_forward(
                configuration, parameters, bind_record(anchor, inputs.input_tensor)
            )
        )
        target = None if inputs.target is None else bind_record(anchor, inputs.target)
        if verb == "backward":
            assert target is not None and facts is not None and result is not None
            require_jax_grad_configuration(configuration)
            backward = backward_with_jax_grad(configuration, parameters, result, target)
            payloads = backward_payloads(
                configuration,
                backward,
                inputs.parameter_artifact.parameter_generation_id,
                batch_identity,
            )
        else:
            payloads = _prediction_payloads(configuration, output, target)
            if cached:
                assert result is not None
                payloads["activation_cache"] = _cache_payload(
                    configuration, parameters, result.activation_cache
                )
        artifacts, outputs = declared_artifacts(request, admission, payloads)
        report = ordinary_report(request, outputs, None)
        if facts is not None:
            report = _report_with_snapshot(
                request,
                configuration,
                inputs.parameter_artifact,
                facts,
                (report, outputs, payloads, cached),
            )
        publication.publish(artifacts, serialize_report(report))
        return report
    except Exception as error:
        report = ordinary_report(request, (), classify_failure(error))
        publication.publish({}, serialize_report(report))
        return report


def execute_ordinary_forward(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Run authenticated graph forward with optional exact retained native-cache capture."""
    return _execute(payload, directory, report_path, "forward")


def execute_ordinary_backward(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Run graph backward and bind its exact gradient snapshot producer."""
    return _execute(payload, directory, report_path, "backward")
