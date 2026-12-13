"""JAX-owned isolated optimizer role and numeric-route admission."""

from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT, TENSORPACK_FORMAT

from kamerton_jax.engine._configuration import require_graph_workload

from .._ordinary_admission import (
    OrdinaryAdmission,
    admit_configuration,
    admit_outputs,
)
from .._ordinary_errors import invalid
from .._ordinary_publication import OrdinaryPublication
from .._ordinary_state_roles import STATE_INPUT_FORMATS, STATE_OUTPUT_FORMATS

APPLY_INPUT_FORMATS = {
    **STATE_INPUT_FORMATS,
    "freeze_selection": PROTOCOL_FORMAT,
    "gradient_snapshot": TENSORPACK_FORMAT,
    "gradient_snapshot_report": PROTOCOL_FORMAT,
}


def admit_apply(
    request: ParsedRequest, directory: Path, publication: OrdinaryPublication
) -> OrdinaryAdmission:
    configuration = admit_configuration(request, "apply-optimizer")
    require_graph_workload(configuration, loss_required=True)
    if configuration.optimizer_configuration is None:
        raise invalid("apply-optimizer requires an explicit optimizer")
    names = tuple(item.name for item in request.inputs)
    if len(set(names)) != len(names) or set(names) not in (
        set(APPLY_INPUT_FORMATS),
        {*APPLY_INPUT_FORMATS, "last_reset_event"},
    ):
        raise invalid(
            "apply requires exact state/freeze/gradient authority and conditional reset history"
        )
    return OrdinaryAdmission(
        configuration, admit_outputs(request, directory, publication, STATE_OUTPUT_FORMATS)
    )
