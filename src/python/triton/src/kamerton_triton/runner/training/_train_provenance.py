"""Current mandatory gradient snapshot and optimizer transition report projections."""

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_canonical.runner.protocol.update_records import state_identity
from kamerton_python_shared.runner.record_projection import project_captured_gradient_snapshot

from .._producer_identity import ProducerFacts
from .._transaction_identity import content_identity, phase_snapshot_identity
from ._train_admission import TrainingAdmission
from ._train_inputs import TrainingInputs
from ._train_outputs import CapturedTrainingOutputs


def training_provenance(
    request: ParsedRequest,
    admission: TrainingAdmission,
    inputs: TrainingInputs,
    facts: ProducerFacts,
    publication: CapturedTrainingOutputs,
) -> dict[str, object]:
    """Bind original input/target content and the incoming graph generation."""

    artifacts, outputs = publication.artifacts, publication.references
    output_by_name = {reference.name: reference for reference in outputs}
    source = {reference.name: reference for reference in request.inputs}
    gradient = output_by_name["gradient_snapshot"]
    payloads = {
        declaration.name: artifacts[path]
        for declaration, path in zip(
            request.expected_outputs,
            admission.destinations,
            strict=True,
        )
    }
    snapshot = project_captured_gradient_snapshot(
        request,
        (gradient, payloads["gradient_snapshot"]),
        (admission.configuration, facts, inputs.parameters),
        phase_snapshot_identity,
    )
    return {
        "snapshots": [snapshot],
        "train_steps": [],
        "selftest": None,
        "source_state_configuration_sha256": inputs.descriptor.configuration_sha256,
        "update_evidence": {
            "before": state_identity(
                request.inputs,
                inputs.parameters.parameter_generation_id,
                after=False,
                update_count=inputs.update_count,
            ),
            "after": state_identity(
                outputs,
                publication.parameter_generation_id,
                after=True,
                update_count=inputs.update_count + 1,
            ),
            "freeze_selection_artifact_identity": content_identity(source["freeze_selection"]),
        },
    }
