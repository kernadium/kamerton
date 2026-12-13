"""Reset-free ordinary train-step with authenticated seven-output report-last publication."""

from dataclasses import replace
from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import parse_request

from .._ordinary_execution import _report, classify_training_failure
from .._ordinary_publication import ForwardPublication
from .._producer_identity import producer_facts
from ._train_admission import admit_train_step
from ._train_execution import execute_native_training
from ._train_inputs import authenticate_training_inputs
from ._train_outputs import training_outputs
from ._train_provenance import training_provenance


def execute_ordinary_train_step(
    payload: bytes,
    request_directory: Path,
    report_path: Path,
) -> EngineReport:
    """Publish one initial or producer-authorized reset-free transaction, with its report last."""

    request = parse_request(payload)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_train_step(request, directory, publication)
        inputs = authenticate_training_inputs(request, admission, directory)
        facts = producer_facts()
        native = execute_native_training(admission, inputs)
        captured = training_outputs(request, admission, inputs, native)
        provenance = training_provenance(request, admission, inputs, facts, captured)
        if producer_facts() != facts:
            raise RuntimeError("producer source/runtime changed during execution")
        report = replace(
            _report(request, captured.references, None),
            provenance=freeze_protocol_json_object(provenance),
        )
        publication.publish(captured.artifacts, serialize_report(report))
        return report
    # PROTOCOL-001 operation_failure.report_first_exit_rule: once the report destination is
    # pinned, every Exception becomes a classified report; only BaseException escapes.
    except Exception as error:
        report = _report(request, (), classify_training_failure(error))
        publication.publish({}, serialize_report(report))
        return report
