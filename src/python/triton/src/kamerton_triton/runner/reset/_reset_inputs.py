"""Complete host authentication of one reset-neurons request before device work.

Order follows PROTOCOL-001 train_and_reset_failure_rules.precedence: every declared artifact's byte
identity, then the request-local selection grammar, then the complete state/generation/lineage
joins, then the source-owned reset PRNG law, all before the native reset action. The native reset
request carries exactly the reset_neurons_request_mapping fields.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import PROTOCOL_FORMAT

from kamerton_triton.optimizer.reset import OptimizerResetRequest

from .._ordinary_artifacts import read_authenticated_artifact
from .._state_inputs import (
    AuthenticatedInitialState,
    adopt_state,
    decode_initial_state,
)
from ._reset_admission import RESET_INPUT_FORMATS, ResetAdmission
from ._reset_material_authority import OptimizerResetAuthority
from ._reset_selection import decode_reset_selection


@dataclass(frozen=True, slots=True)
class ResetInputs:
    """Original authenticated bytes, the joined current state and the native reset authority."""

    payloads: Mapping[str, bytes]
    state: AuthenticatedInitialState
    reset_request: OptimizerResetRequest
    authority: OptimizerResetAuthority


def authenticate_reset_inputs(
    request: ParsedRequest, admission: ResetAdmission, directory: Path
) -> ResetInputs:
    """Authenticate every supplied artifact and join, then bind the exact native request."""

    references = {reference.name: reference for reference in request.inputs}
    payloads = {
        name: read_authenticated_artifact(
            reference,
            directory,
            RESET_INPUT_FORMATS.get(name, PROTOCOL_FORMAT),
            configuration=admission.configuration,
        )
        for name, reference in references.items()
    }
    configuration = admission.configuration
    coordinates = decode_reset_selection(
        configuration.model_configuration, payloads["reset_selection"]
    )
    state = decode_initial_state(request, configuration, payloads)
    state, _count = adopt_state(request, configuration, directory, state, payloads)
    reset_request = OptimizerResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration.configuration_sha256,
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
    authority = OptimizerResetAuthority(
        configuration_payload=configuration.serialize(),
        configuration_byte_count=configuration.byte_count,
        configuration_digest=configuration.configuration_sha256,
        initialization_record_payload=payloads["initialization_record"],
        initialization_record_byte_count=len(payloads["initialization_record"]),
        initialization_record_digest=references["initialization_record"].sha256,
    )
    return ResetInputs(MappingProxyType(payloads), state, reset_request, authority)


__all__ = ["ResetInputs", "authenticate_reset_inputs"]
