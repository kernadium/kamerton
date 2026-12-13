"""Reset-free ordinary train with authenticated contiguous pairs and atomic final-state output."""

from dataclasses import replace
from pathlib import Path

from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest, parse_request
from kamerton_canonical.runner.protocol.update_records import state_identity

from .._ordinary_execution import _report, classify_training_failure
from .._ordinary_publication import ForwardPublication
from .._producer_identity import ProducerFacts, producer_facts
from .._transaction_identity import content_identity
from ._train_outputs import CapturedTrainingOutputs
from ._train_sequence_admission import admit_train
from ._train_sequence_execution import execute_training_sequence
from ._train_sequence_inputs import TrainingSequenceInputs, authenticate_train_sequence


def execute_ordinary_train(
    payload: bytes, request_directory: Path, report_path: Path
) -> EngineReport:
    """Publish four final artifacts and the complete inline transition only after every step."""

    request = parse_request(payload)
    directory = request_directory.absolute()
    publication = ForwardPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_train(request, directory, publication)
        inputs = authenticate_train_sequence(request, admission, directory)
        facts = producer_facts()
        return publish_training_result(
            request,
            inputs,
            facts,
            execute_training_sequence(request, admission, inputs),
            publication,
        )
    except Exception as error:
        report = _report(request, (), classify_training_failure(error))
        publication.publish({}, serialize_report(report))
        return report


def publish_training_result(
    request: ParsedRequest,
    inputs: TrainingSequenceInputs,
    facts: ProducerFacts,
    produced: tuple[CapturedTrainingOutputs, list[dict[str, object]]],
    publication: ForwardPublication,
) -> EngineReport:
    """One report/provenance boundary for complete requests and session FINISH."""
    captured, steps = produced
    source = {reference.name: reference for reference in request.inputs}
    provenance = {
        "snapshots": [],
        "train_steps": steps,
        "selftest": None,
        "source_state_configuration_sha256": inputs.initial.descriptor.configuration_sha256,
        "update_evidence": {
            "before": state_identity(
                request.inputs,
                inputs.initial.parameters.parameter_generation_id,
                after=False,
                update_count=inputs.initial.update_count,
            ),
            "after": state_identity(
                captured.references,
                captured.parameter_generation_id,
                after=True,
                update_count=inputs.initial.update_count + captured.completed_steps,
            ),
            "freeze_selection_artifact_identity": content_identity(source["freeze_selection"]),
        },
    }
    if producer_facts() != facts:
        raise RuntimeError("producer source/runtime changed during train execution")
    report = replace(
        _report(request, captured.references, None),
        provenance=freeze_protocol_json_object(provenance),
    )
    publication.publish(captured.artifacts, serialize_report(report))
    return report
