"""JAX-owned finite train roles and complete host authentication before device work."""

from dataclasses import dataclass, replace
from pathlib import Path

from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.ports import OptimizerError
from kamerton_canonical.runner.protocol.protocol_records import decode_freeze_selection_json
from kamerton_canonical.runner.protocol.request_records import (
    ParsedRequest,
    RequestArtifactReference,
)
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT
from kamerton_python_shared.training.train_sequence import (
    TRAIN_CONTROL_ROLE,
    TrainSequenceRoles,
    admit_train_sequence_control,
    has_train_sequence_control,
    require_update_count_bound,
    train_sequence_roles,
)

from kamerton_jax.engine._configuration import require_graph_workload
from kamerton_jax.optimizer.freeze import FreezeSelection, authenticate_freeze_selection
from kamerton_jax.tensorpack import TensorRecord

from .._ordinary_admission import (
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from .._ordinary_artifacts import read_artifact, require_input_capacity
from .._ordinary_errors import OrdinaryRequestError, invalid, unsupported
from .._ordinary_graph import source_record
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_state_roles import (
    STATE_OUTPUT_FORMATS,
    TRAIN_INPUT_FORMATS,
    TRAIN_OUTPUT_FORMATS,
)
from .._state_inputs import AuthenticatedInitialState, adopt_state, decode_initial_state
from .._transaction_identity import source_transaction_identity


@dataclass(frozen=True, slots=True)
class TrainingBatch:
    sources: tuple[RequestArtifactReference, RequestArtifactReference]
    input_tensor: TensorRecord
    target: TensorRecord
    batch_identity: str


@dataclass(frozen=True, slots=True)
class TrainingInputs:
    payloads: dict[str, bytes]
    state: AuthenticatedInitialState
    freeze_selection: FreezeSelection
    batches: tuple[TrainingBatch, ...]
    update_count: int
    step_count: int
    cyclic: bool


def training_plan(
    request: ParsedRequest, *, session_work_limit: int | None = None
) -> TrainSequenceRoles:
    """Validate finite train-step or train roles and optional session-only cyclic control."""
    names = tuple(item.name for item in request.inputs)
    if len(set(names)) != len(names):
        raise invalid("training input roles must be unique")
    outputs = {item.name for item in request.expected_outputs}
    if "diagnostic_capture_selection" in names or "diagnostic_capture" in outputs:
        raise unsupported(f"{request.verb}.diagnostic_capture")
    if request.verb == "train-step":
        if has_train_sequence_control(request):
            raise invalid("train_sequence_control is admitted only for session train")
        shared = set(TRAIN_INPUT_FORMATS) - {"input", "target"}
        optional = {"parameter_state_report", "last_reset_event"} & set(names)
        if not shared <= set(names):
            raise invalid("training requires every shared state and freeze authority")
        pairs = set(names) - shared - optional
        if pairs != {"input", "target"}:
            raise invalid("train-step requires exact input and target roles")
        references = {item.name: item for item in request.inputs}
        return TrainSequenceRoles(((references["input"], references["target"]),), None)
    try:
        return train_sequence_roles(request, session_work_limit=session_work_limit)
    except ValueError as error:
        raise invalid(str(error)) from error


def admit_training(
    request: ParsedRequest,
    directory: Path,
    publication: OrdinaryPublication,
    *,
    session_work_limit: int | None = None,
) -> OrdinaryAdmission:
    training_plan(request, session_work_limit=session_work_limit)
    configuration = admit_configuration(request, request.verb)
    require_graph_workload(configuration, loss_required=True)
    if configuration.optimizer_configuration is None:
        raise invalid("training requires an explicit optimizer configuration")
    formats = TRAIN_OUTPUT_FORMATS if request.verb == "train-step" else STATE_OUTPUT_FORMATS
    return OrdinaryAdmission(configuration, admit_outputs(request, directory, publication, formats))


def authenticate_training_inputs(
    request: ParsedRequest,
    admission: OrdinaryAdmission,
    directory: Path,
    *,
    session_work_limit: int | None = None,
) -> TrainingInputs:
    """Authenticate control, every pair, state, lineage and freeze before the first update."""
    plan = training_plan(request, session_work_limit=session_work_limit)
    pairs = plan.pairs
    formats = {
        **TRAIN_INPUT_FORMATS,
        "parameter_state_report": PROTOCOL_FORMAT,
        "last_reset_event": PROTOCOL_FORMAT,
    }
    configuration = admission.configuration
    require_input_capacity(request, configuration)
    try:
        step_count = admit_train_sequence_control(
            plan,
            lambda ref: read_artifact(ref, directory, PROTOCOL_FORMAT),
        )
    except ValueError as error:
        raise invalid(str(error)) from error
    payloads = {
        item.name: read_artifact(
            item,
            directory,
            formats.get(item.name, TENSORPACK_FORMAT),
            configuration=configuration,
        )
        for item in request.inputs
        if item.name != TRAIN_CONTROL_ROLE
    }
    batches = []
    for pair in pairs:
        source, target = (
            replace(item, name=role) for item, role in zip(pair, ("input", "target"), strict=True)
        )
        batches.append(
            TrainingBatch(
                pair,
                source_record(configuration, source, payloads[pair[0].name]),
                source_record(configuration, target, payloads[pair[1].name]),
                source_transaction_identity(source, target),
            )
        )
    state = decode_initial_state(request, configuration, payloads)
    state, count = adopt_state(request, configuration, directory, state, payloads)
    try:
        require_update_count_bound(count, step_count)
    except ValueError as error:
        raise invalid(str(error)) from error
    reference = next(item for item in request.inputs if item.name == "freeze_selection")
    try:
        freeze = decode_freeze_selection_json(
            configuration.model_configuration,
            payloads["freeze_selection"],
            expected_byte_count=int(reference.byte_count),
            expected_sha256=reference.sha256,
        )
    except OptimizerError as error:
        raise invalid(str(error)) from error
    except CanonicalReferenceError as error:
        raise OrdinaryRequestError("io_or_format_error", 4, str(error)) from error
    authenticate_freeze_selection(configuration, freeze)
    return TrainingInputs(
        payloads, state, freeze, tuple(batches), count, step_count=step_count, cyclic=plan.cyclic
    )
