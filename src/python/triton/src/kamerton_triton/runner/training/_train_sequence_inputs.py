"""Authenticate all train pairs and complete incoming state before the first private update."""

from dataclasses import dataclass, replace
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT
from kamerton_python_shared.training.train_sequence import (
    TRAIN_CONTROL_ROLE,
    admit_train_sequence_control,
    require_update_count_bound,
)

from kamerton_triton.tensorpack import TensorRecord

from .._ordinary_artifacts import read_authenticated_artifact, source_record
from .._ordinary_errors import invalid
from .._transaction_identity import source_transaction_identity
from ._train_admission import TRAIN_INPUT_FORMATS, TrainingAdmission
from ._train_inputs import TrainingInputs, authenticate_training_material
from ._train_sequence_admission import sequence_plan


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    sources: tuple[RequestArtifactReference, RequestArtifactReference]
    input_tensor: TensorRecord
    target: TensorRecord
    batch_identity: str


@dataclass(frozen=True, slots=True)
class TrainingSequenceInputs:
    initial: TrainingInputs
    batches: tuple[TrainingBatch, ...]
    step_count: int
    cyclic: bool


def authenticate_train_sequence(
    request: ParsedRequest,
    admission: TrainingAdmission,
    directory: Path,
    *,
    session_work_limit: int | None = None,
) -> TrainingSequenceInputs:
    """Retain actual step role identities while normalizing only private graph/transaction roles."""

    plan = sequence_plan(request, session_work_limit=session_work_limit)
    pairs = plan.pairs
    try:
        step_count = admit_train_sequence_control(
            plan,
            lambda ref: read_authenticated_artifact(ref, directory, PROTOCOL_FORMAT),
        )
    except ValueError as error:
        raise invalid(str(error)) from error
    formats = {
        **TRAIN_INPUT_FORMATS,
        **dict.fromkeys(
            ("parameter_state_report", "last_reset_event"),
            PROTOCOL_FORMAT,
        ),
    }
    payloads = {
        reference.name: read_authenticated_artifact(
            reference,
            directory,
            formats.get(reference.name, TENSORPACK_FORMAT),
            configuration=admission.configuration,
        )
        for reference in request.inputs
        if reference.name != TRAIN_CONTROL_ROLE
    }
    batches = []
    for source in pairs:
        input_reference, target_reference = (
            replace(reference, name=role)
            for reference, role in zip(source, ("input", "target"), strict=True)
        )
        batches.append(
            TrainingBatch(
                source,
                source_record(admission.configuration, input_reference, payloads[source[0].name]),
                source_record(admission.configuration, target_reference, payloads[source[1].name]),
                source_transaction_identity(input_reference, target_reference),
            )
        )
    initial = authenticate_training_material(request, admission, directory, payloads, pairs[0])
    try:
        require_update_count_bound(initial.update_count, step_count)
    except ValueError as error:
        raise invalid(str(error)) from error
    return TrainingSequenceInputs(
        initial, tuple(batches), step_count=step_count, cyclic=plan.cyclic
    )
