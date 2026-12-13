"""JAX reset selection and complete state/PRNG authentication before any allocation."""

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.protocol.protocol_records import (
    ResetSelectionFormatError,
    ResetSelectionShapeError,
    decode_reset_selection,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT
from kamerton_python_shared.runner.request_transport import decode_bounded_reset_coordinates

from kamerton_jax.configuration import ModelConfiguration, serialize_configuration
from kamerton_jax.optimizer import OptimizerResetRequest

from .._ordinary_admission import OrdinaryAdmission
from .._ordinary_artifacts import read_artifact, require_input_capacity
from .._ordinary_errors import OrdinaryRequestError, invalid
from .._ordinary_state_roles import RESET_INPUT_FORMATS
from .._state_inputs import AuthenticatedInitialState, adopt_state, decode_initial_state


@dataclass(frozen=True, slots=True)
class ResetInputs:
    payloads: Mapping[str, bytes]
    state: AuthenticatedInitialState
    reset_request: OptimizerResetRequest


def _coordinates(model: ModelConfiguration, payload: bytes) -> tuple[tuple[int, int], ...]:
    try:
        values = decode_reset_selection(payload)
    except ResetSelectionFormatError as error:
        raise OrdinaryRequestError("io_or_format_error", 4, str(error)) from error
    except ResetSelectionShapeError as error:
        raise invalid(str(error)) from error
    return decode_bounded_reset_coordinates(
        values,
        block_count=model.block_count,
        intermediate_width=model.intermediate_width,
        usage_error=invalid,
    )


def authenticate_reset_inputs(
    request: ParsedRequest, admission: OrdinaryAdmission, directory: Path
) -> ResetInputs:
    configuration = admission.configuration
    require_input_capacity(request, configuration)
    references = {item.name: item for item in request.inputs}
    payloads = {
        name: read_artifact(
            item,
            directory,
            RESET_INPUT_FORMATS.get(name, PROTOCOL_FORMAT),
            configuration=configuration,
        )
        for name, item in references.items()
    }
    coordinates = _coordinates(configuration.model_configuration, payloads["reset_selection"])
    state = decode_initial_state(request, configuration, payloads)
    state, _count = adopt_state(request, configuration, directory, state, payloads)
    reset_request = OptimizerResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=hashlib.sha256(serialize_configuration(configuration)).hexdigest(),
        current_parameter_generation_id=state.descriptor.parameter_generation_id,
        parameter_seed_identity=state.initialization.parameter_seed,
        selected_coordinates=coordinates,
        neuron_reset_generation_ledger_payload=payloads["neuron_reset_ledger"],
        neuron_reset_generation_ledger_sha256=references["neuron_reset_ledger"].sha256,
        initialization_event_identity_sha256=state.ledger.initialization_event_identity_sha256,
        action_identity_sha256=request.request_sha256,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )
    return ResetInputs(MappingProxyType(payloads), state, reset_request)
