"""Complete optimizer state, reset history and producer-bound gradients before upload."""

from functools import partial
from pathlib import Path

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT
from kamerton_python_shared.training.apply_records import (
    ApplyArtifactReaders,
    ApplyInputFields,
)

from kamerton_triton.optimizer import FreezeSelection

from .._ordinary_admission import ForwardAdmission
from .._ordinary_artifacts import read_authenticated_artifact
from .._ordinary_errors import ForwardRequestError, invalid
from .._producer_identity import ProducerFacts
from .._state_inputs import (
    AuthenticatedInitialState,
    decode_initial_state,
    require_fresh_state,
    require_initial_joins,
    require_state_lineage,
)
from ._apply_admission import APPLY_INPUT_FORMATS
from ._apply_gradient import GradientAuthority, authenticate_gradients

ApplyInputs = ApplyInputFields[AuthenticatedInitialState, GradientAuthority, FreezeSelection]


def authenticate_apply_inputs(
    request: ParsedRequest, admission: ForwardAdmission, directory: Path, facts: ProducerFacts
) -> ApplyInputs:
    formats = {**APPLY_INPUT_FORMATS, "last_reset_event": PROTOCOL_FORMAT}
    return ApplyArtifactReaders.read_request(
        (request, admission.configuration, facts),
        (
            directory,
            formats,
            partial(read_authenticated_artifact, configuration=admission.configuration),
        ),
        (
            decode_initial_state,
            require_state_lineage,
            authenticate_gradients,
        ),
        (require_fresh_state, require_initial_joins),
        (invalid, lambda message: ForwardRequestError("io_or_format_error", 4, message)),
    )
