"""PROTOCOL-001 ordinary initialization: exact graph-only and training branches."""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import (
    INIT_GRAPH_OUTPUT_FORMATS,
    INIT_TRAINING_OUTPUT_FORMATS,
    PROTOCOL_FORMAT,
)

from kamerton_triton.configuration import AdmittedConfiguration

from ._ordinary_admission import (
    OutputRefusals,
    admit_state_configuration,
    pinned_destinations,
    require_resolved_route,
)
from ._ordinary_artifacts import require_parameter_plan_budget
from ._ordinary_errors import invalid
from ._ordinary_publication import ForwardPublication

_OUTPUT_REFUSALS: Final = OutputRefusals(
    "init output contract or media type is invalid", "init destinations must be distinct"
)


@dataclass(frozen=True, slots=True)
class InitializationAdmission:
    """Authenticated batch-free configuration and all private output destinations."""

    configuration: AdmittedConfiguration
    destinations: tuple[Path, ...]


def _configuration(request: ParsedRequest) -> AdmittedConfiguration:
    configuration = admit_state_configuration(request, "init")
    if configuration.workload_configuration is not None:
        raise invalid("init requires null workload_configuration")
    require_resolved_route(request, configuration, "init")
    require_parameter_plan_budget(configuration)
    return configuration


def admit_initialization(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> InitializationAdmission:
    """Validate roles and route before any artifact read or native allocation."""

    configuration = _configuration(request)
    if len(request.inputs) != 1 or request.inputs[0].name != "initialization_input":
        raise invalid("init requires exactly its authenticated initialization_input")
    reference = request.inputs[0]
    if (reference.contract_id, reference.media_type) != PROTOCOL_FORMAT:
        raise invalid("init input contract or media type is invalid")
    formats = (
        INIT_GRAPH_OUTPUT_FORMATS
        if configuration.optimizer_configuration is None
        else INIT_TRAINING_OUTPUT_FORMATS
    )
    names = tuple(item.name for item in request.expected_outputs)
    if len(names) != len(formats) or set(names) != formats.keys():
        raise invalid("init output roles differ from its graph-only or training branch")
    return InitializationAdmission(
        configuration,
        pinned_destinations(
            request,
            formats,
            directory,
            publication=publication,
            refusals=_OUTPUT_REFUSALS,
        ),
    )
