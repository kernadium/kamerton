"""H-approved retained forward publication through Triton's existing graph and native cache."""

from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import EngineReport, serialize_report
from kamerton_canonical.runner.protocol.request_records import ParsedRequest

from kamerton_triton import engine
from kamerton_triton._internal import forward_runtime
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.cache.cache_persistence import capture_cache_records
from kamerton_triton.engine.prediction.prediction import loss_from_forward
from kamerton_triton.tensorpack import TensorRecord, encode

from .._artifact_budgets import artifact_budget
from .._ordinary_admission import ForwardAdmission, admit_forward
from .._ordinary_artifacts import FORWARD_RESOURCE_BUDGET
from .._ordinary_errors import invalid
from .._ordinary_execution import (
    _authenticate_inputs,
    _bind_record,
    _classify,
    _declared_artifacts,
    _ForwardInputs,
    _phase_snapshot_report,
    _report,
    output_record,
)
from .._ordinary_publication import ForwardPublication
from .._producer_identity import producer_facts
from .._transaction_identity import phase_snapshot_identity


def _require_cache_budget(admission: ForwardAdmission) -> None:
    budget = FORWARD_RESOURCE_BUDGET
    extent = artifact_budget(admission.configuration, "activation_cache")
    if (
        extent.maximum_tensor_count > budget.maximum_tensor_count
        or extent.maximum_total_payload_bytes > budget.maximum_total_payload_bytes
        or extent.maximum_file_bytes > budget.maximum_file_bytes
    ):
        raise invalid("complete native cache exceeds the artifact resource budget")


def retained_forward_payloads(
    admission: ForwardAdmission, inputs: _ForwardInputs, batch_identity: str
) -> dict[str, bytes]:
    """Execute forward once, preserve every backward allocation, and capture exact storage bits."""

    anchor = forward_runtime.create_device_anchor()
    device = engine.EngineDevice(anchor, forward_runtime.TorchEngineDeviceOperations())
    configuration = admission.configuration
    parameters = engine.load_state(
        configuration, inputs.parameters, inputs.parameter_artifact, device
    ).parameters
    result = engine.forward(
        configuration,
        parameters,
        _bind_record(anchor, inputs.input_tensor),
        batch_identity=batch_identity,
    )
    dtype = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    shape = (
        configuration.require_workload().batch_size,
        configuration.model_configuration.output_width,
    )
    records = capture_cache_records(configuration, parameters, result.activation_cache)
    configuration_bytes = configuration.serialize()
    metadata = TensorRecord(
        "activation_cache.configuration",
        ElementDataType.UINT8,
        (len(configuration_bytes),),
        configuration_bytes,
    )
    payloads = {
        "activation_cache": encode((*records, metadata), FORWARD_RESOURCE_BUDGET),
        "output": encode(
            (output_record("output", result.output, (shape, dtype)),),
            artifact_budget(configuration, "output"),
        ),
    }
    if inputs.target is not None:
        loss = loss_from_forward(
            configuration, parameters, result, _bind_record(anchor, inputs.target)
        )
        payloads["loss"] = encode(
            (output_record("loss", loss, ((), ElementDataType.FP32)),),
            artifact_budget(configuration, "loss"),
        )
    return payloads


def execute_cached_forward(
    request: ParsedRequest, request_directory: Path, report_path: Path
) -> EngineReport:
    """Publish the declared output/loss/cache together and its producer report last."""

    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_forward(request, directory, publication)
        _require_cache_budget(admission)
        inputs = _authenticate_inputs(request, admission, directory)
        facts = producer_facts()
        payloads = retained_forward_payloads(admission, inputs, "forward_" + request.request_sha256)
        artifacts, outputs = _declared_artifacts(request, admission, payloads)
        reference = next(item for item in outputs if item.name == "activation_cache")
        snapshot = phase_snapshot_identity(
            (request, request.verb, request.inputs),
            admission.configuration,
            facts,
            inputs.parameter_artifact,
            (reference, payloads["activation_cache"]),
        )
        if producer_facts() != facts:
            raise RuntimeError("producer source/runtime changed during execution")
        report = _phase_snapshot_report(request, outputs, snapshot)
        publication.publish(artifacts, serialize_report(report))
        return report
    except Exception as error:
        report = _report(request, (), _classify(error))
        publication.publish({}, serialize_report(report))
        return report
