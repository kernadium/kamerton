"""PROTOCOL-001 isolated optimizer roles; no graph execution or reset replay."""

from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT

from .._ordinary_admission import (
    ForwardAdmission,
    OutputRefusals,
    admit_graph_route,
    pinned_destinations,
    unique_roles,
)
from .._ordinary_errors import invalid
from .._ordinary_publication import ForwardPublication
from ._train_admission import TRAIN_INPUT_FORMATS, TRAIN_OUTPUT_FORMATS

APPLY_INPUT_FORMATS = {
    **{
        name: value
        for name, value in TRAIN_INPUT_FORMATS.items()
        if name not in ("input", "target")
    },
    "gradient_snapshot": TENSORPACK_FORMAT,
    "gradient_snapshot_report": PROTOCOL_FORMAT,
}
APPLY_OUTPUT_FORMATS = {
    name: value for name, value in TRAIN_OUTPUT_FORMATS.items() if name.startswith("next_")
}
_OUTPUT_REFUSALS = OutputRefusals(
    "apply-optimizer output format differs", "apply-optimizer destinations must be distinct"
)


def admit_apply(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> ForwardAdmission:
    configuration = admit_graph_route(request, "apply-optimizer", loss_required=True)
    if configuration.optimizer_configuration is None:
        raise invalid("apply-optimizer requires an optimizer configuration")
    inputs, outputs = unique_roles(request)
    if set(inputs) not in (set(APPLY_INPUT_FORMATS), {*APPLY_INPUT_FORMATS, "last_reset_event"}):
        raise invalid("apply-optimizer requires its exact eight inputs and conditional reset event")
    if set(outputs) != set(APPLY_OUTPUT_FORMATS):
        raise invalid("apply-optimizer requires exactly four next-state outputs")
    return ForwardAdmission(
        configuration,
        pinned_destinations(
            request,
            APPLY_OUTPUT_FORMATS,
            directory,
            publication=publication,
            refusals=_OUTPUT_REFUSALS,
        ),
    )
