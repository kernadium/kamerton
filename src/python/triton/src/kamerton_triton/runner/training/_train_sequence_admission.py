"""Current ordinary train role pairing and four-output admission, with optional session control."""

from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.training.train_sequence import (
    TrainSequenceRoles,
    train_sequence_roles,
)

from .._ordinary_admission import (
    OutputRefusals,
    admit_graph_route,
    pinned_destinations,
)
from .._ordinary_errors import invalid
from .._ordinary_publication import ForwardPublication
from ._train_admission import TRAIN_OUTPUT_FORMATS, TrainingAdmission

SEQUENCE_OUTPUT_FORMATS = {
    name: value for name, value in TRAIN_OUTPUT_FORMATS.items() if name.startswith("next_")
}
_OUTPUT_REFUSALS = OutputRefusals(
    "train final output contract or media type differs",
    "train final output destinations must be distinct",
)


def sequence_plan(
    request: ParsedRequest, *, session_work_limit: int | None = None
) -> TrainSequenceRoles:
    """Validate unique contiguous pairs and optional session-only cyclic control."""
    try:
        return train_sequence_roles(request, session_work_limit=session_work_limit)
    except ValueError as error:
        raise invalid(str(error)) from error


def admit_train(
    request: ParsedRequest,
    directory: Path,
    publication: ForwardPublication,
    *,
    session_work_limit: int | None = None,
) -> TrainingAdmission:
    """Admit grammar before artifacts, then the existing exact training route."""

    sequence_plan(request, session_work_limit=session_work_limit)
    configuration = admit_graph_route(request, "train", loss_required=True)
    if configuration.optimizer_configuration is None:
        raise invalid("train requires an explicit optimizer configuration")
    return TrainingAdmission(
        configuration,
        pinned_destinations(
            request,
            SEQUENCE_OUTPUT_FORMATS,
            directory,
            publication=publication,
            refusals=_OUTPUT_REFUSALS,
        ),
    )
