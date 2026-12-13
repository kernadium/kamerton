"""JAX ordinary train-step/train bodies with complete state and report-last publication."""

from collections.abc import Callable
from dataclasses import replace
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
from kamerton_canonical.runner.protocol.update_records import state_identity
from kamerton_python_shared.runner.record_projection import project_captured_gradient_snapshot

from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_artifacts import declared_artifacts
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_report import classify_failure, ordinary_report
from .._producer_identity import ProducerFacts, producer_facts
from .._transaction_identity import content_identity, phase_snapshot_identity
from ._training_execution import (
    capture_training_graph,
    capture_training_state,
    execute_resident_training,
    load_training_state,
)
from ._training_inputs import TrainingInputs, admit_training, authenticate_training_inputs
from .prepared_training import CapturedTrainingResult, PreparedTraining


def _execute_training(
    admission: OrdinaryAdmission, inputs: TrainingInputs
) -> CapturedTrainingResult:
    with PreparedTraining(admission, inputs) as prepared:
        prepared.run(prepared.work_limit)
        return prepared.finish()


def _training_provenance(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    inputs: TrainingInputs,
    facts: ProducerFacts,
    captured: tuple[tuple[RequestArtifactReference, ...], CapturedTrainingResult],
) -> dict[str, object]:
    outputs, produced = captured
    snapshot: list[dict[str, object]] = []
    if request.verb == "train-step":
        gradient = next(item for item in outputs if item.name == "gradient_snapshot")
        snapshot.append(
            project_captured_gradient_snapshot(
                request,
                (gradient, produced.payloads["gradient_snapshot"]),
                (admission.configuration, facts, inputs.state.parameters),
                phase_snapshot_identity,
            )
        )
    freeze = next(item for item in request.inputs if item.name == "freeze_selection")
    return {
        "snapshots": snapshot,
        "train_steps": produced.train_steps if request.verb == "train" else [],
        "selftest": None,
        "source_state_configuration_sha256": inputs.state.descriptor.configuration_sha256,
        "update_evidence": {
            "before": state_identity(
                request.inputs,
                inputs.state.parameters.parameter_generation_id,
                after=False,
                update_count=inputs.update_count,
            ),
            "after": state_identity(
                outputs,
                produced.parameter_generation_id,
                after=True,
                update_count=inputs.update_count + produced.completed_steps,
            ),
            "freeze_selection_artifact_identity": content_identity(freeze),
        },
    }


def execute_ordinary_training(payload: bytes, directory: Path, report_path: Path) -> EngineReport:
    """Authenticate batches first, retain resident state, then publish complete outputs/report."""
    request = parse_request(payload)
    directory = directory.absolute()
    publication = OrdinaryPublication(request.output_directory, directory, report_path)
    try:
        admission = admit_training(request, directory, publication)
        inputs = authenticate_training_inputs(request, admission, directory)
        facts = producer_facts()
        if request.verb == "train-step":
            resident = load_training_state(admission, inputs)
            with resident.programs:
                result = execute_resident_training(admission, inputs, resident, inputs.batches[0])
                payloads = capture_training_graph(admission, inputs, result)
                payloads.update(capture_training_state(admission, inputs, resident, result))
            produced = CapturedTrainingResult(
                payloads, result.parameters.parameter_generation_id, [], 1
            )
        else:
            produced = _execute_training(admission, inputs)
        publish = training_result_publisher(request, admission, inputs, facts, publication)
        return publish(produced)
    except Exception as error:
        report = ordinary_report(request, (), classify_failure(error))
        publication.publish({}, serialize_report(report))
        return report


def training_result_publisher(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    inputs: TrainingInputs,
    facts: ProducerFacts,
    publication: OrdinaryPublication,
) -> Callable[[CapturedTrainingResult], EngineReport]:
    """Use one ordinary report/provenance boundary for complete requests and session FINISH."""

    def publish(produced: CapturedTrainingResult) -> EngineReport:
        artifacts, outputs = declared_artifacts(request, admission, produced.payloads)
        provenance = _training_provenance(request, admission, inputs, facts, (outputs, produced))
        if producer_facts() != facts:
            raise RuntimeError("producer source/runtime changed during training execution")
        report = replace(
            ordinary_report(request, outputs, None),
            provenance=freeze_protocol_json_object(provenance),
        )
        publication.publish(artifacts, serialize_report(report))
        return report

    return publish
