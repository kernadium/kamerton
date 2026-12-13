"""Atomic OPT-AGE-001 neuron reset over parameters, optimizer state, ledger, and event."""

from collections.abc import Mapping, Sequence
from copy import replace
from dataclasses import dataclass
from typing import final

from ...configuration import OptimizerConfiguration
from ...configuration.consumed_versions import neuron_reset_event_versions
from ...data_type import FloatTensor
from ...errors import CanonicalReferenceError
from ..cohorts import intermediate_update_cohort_ordinal
from ..ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerParameterPlan,
    OptimizerParameterRegistryPort,
    OptimizerParameterSpec,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    authenticate_optimizer_parameter_registry,
    optimizer_reset_prng_semantics_id,
    publish_optimizer_parameter_registry,
)
from ..update.core import (
    OptimizerState,
    _authenticate_optimizer_state,
    _AuthenticatedOptimizerState,
    _validated_optimizer_configuration,
)
from .neuron_reset_event import (
    NeuronResetEvent,
    NeuronResetEventSlice,
    _require_sha256,
    bind_neuron_reset_event_generation,
    encode_neuron_reset_event,
    neuron_reset_event_sha256,
)
from .neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    advance_neuron_reset_generation_ledger,
    decode_neuron_reset_generation_ledger,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
    validate_neuron_reset_generation_ledger,
)
from .neuron_reset_material import (
    _AuthenticatedOptimizerResetSlice,
    _build_reset_optimizer_state,
    apply_private_resets,
    authenticate_and_decode_reset_material,
    authenticate_reset_material_request,
    block_weight_names,
    reset_slice_sha256,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetRequest:
    """Carry the exact closed external reset authorities and selected coordinates."""

    configuration_identity: str
    configuration_digest: str
    current_parameter_generation_id: str
    parameter_seed_identity: str
    selected_coordinates: tuple[tuple[int, int], ...]
    neuron_reset_generation_ledger_payload: bytes
    neuron_reset_generation_ledger_sha256: str
    initialization_event_identity_sha256: str
    action_identity_sha256: str
    policy_identity_sha256: str | None
    prng_semantics_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetResult:
    """Publish one immutable all-or-nothing neuron reset candidate."""

    parameter_registry: Mapping[str, FloatTensor]
    optimizer_state: OptimizerState
    neuron_reset_generation_ledger: NeuronResetGenerationLedger
    neuron_reset_generation_ledger_payload: bytes
    neuron_reset_generation_ledger_sha256: str
    event: NeuronResetEvent
    event_payload: bytes
    event_sha256: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerNeuronResetPorts:
    """Name the two consumer-owned provider seams required by neuron reset."""

    parameter_registry_port: OptimizerParameterRegistryPort
    reset_material_provider: OptimizerResetMaterialProviderPort


def _snapshot_neuron_reset_request(value: object) -> NeuronResetRequest:
    if type(value) is not NeuronResetRequest:
        raise CanonicalReferenceError("request must be an exact NeuronResetRequest")
    try:
        return replace(value)
    except AttributeError as error:
        raise CanonicalReferenceError("request must be a complete NeuronResetRequest") from error


def _snapshot_neuron_reset_ports(value: object) -> OptimizerNeuronResetPorts:
    if type(value) is not OptimizerNeuronResetPorts:
        raise CanonicalReferenceError("ports must be an exact OptimizerNeuronResetPorts")
    try:
        ports = replace(value)
    except AttributeError as error:
        raise CanonicalReferenceError("ports must be complete") from error
    if not isinstance(ports.parameter_registry_port, OptimizerParameterRegistryPort):
        raise CanonicalReferenceError("parameter_registry_port must implement its exact port")
    if not isinstance(ports.reset_material_provider, OptimizerResetMaterialProviderPort):
        raise CanonicalReferenceError("reset_material_provider must implement its exact port")
    return ports


type _AuthenticatedRequest = tuple[
    Mapping[str, FloatTensor],
    _AuthenticatedOptimizerState,
    NeuronResetGenerationLedger,
    NeuronResetGenerationLedger,
    Sequence[OptimizerParameterSpec],
]
type _CurrentOptimizerValues = tuple[Mapping[str, FloatTensor], OptimizerState]


def _authenticate_external_authorities(request: NeuronResetRequest) -> None:
    if (
        type(request.configuration_identity) is not str
        or request.configuration_identity != OPTIMIZER_RESET_CONFIGURATION_IDENTITY
    ):
        raise CanonicalReferenceError("reset request configuration identity mismatch")
    _require_sha256(request.configuration_digest, "configuration_digest")
    _require_sha256(request.current_parameter_generation_id, "current_parameter_generation_id")
    if type(request.parameter_seed_identity) is not str or not request.parameter_seed_identity:
        raise CanonicalReferenceError("parameter_seed_identity must be a nonempty opaque identity")
    _require_sha256(request.action_identity_sha256, "action_identity_sha256")
    _require_sha256(
        request.initialization_event_identity_sha256,
        "initialization_event_identity_sha256",
    )
    if request.policy_identity_sha256 is not None:
        _require_sha256(request.policy_identity_sha256, "policy_identity_sha256")
    if (
        type(request.prng_semantics_id) is not str
        or request.prng_semantics_id != optimizer_reset_prng_semantics_id()
    ):
        raise CanonicalReferenceError("reset request PRNG semantics mismatch")


def _authenticate_request(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: OptimizerConfiguration,
    current: _CurrentOptimizerValues,
    request: NeuronResetRequest,
    parameter_registry_port: OptimizerParameterRegistryPort,
) -> _AuthenticatedRequest:
    optimizer_configuration = _validated_optimizer_configuration(optimizer_configuration)
    request = _snapshot_neuron_reset_request(request)
    parameter_registry, optimizer_state = current
    _authenticate_external_authorities(request)
    parameters, parameter_generation_id, specifications = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=parameter_registry,
        registry_port=parameter_registry_port,
    )
    if request.current_parameter_generation_id != parameter_generation_id:
        raise CanonicalReferenceError("reset request parameter generation mismatch")
    authenticated_state = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        parameter_generation_id=parameter_generation_id,
        optimizer_state=optimizer_state,
    )
    expected_ledger_digest = _require_sha256(
        request.neuron_reset_generation_ledger_sha256,
        "neuron_reset_generation_ledger_sha256",
    )
    actual_ledger_digest = neuron_reset_generation_ledger_sha256(
        request.neuron_reset_generation_ledger_payload
    )
    if actual_ledger_digest != expected_ledger_digest:
        raise CanonicalReferenceError("neuron reset generation ledger SHA-256 mismatch")
    ledger = decode_neuron_reset_generation_ledger(
        parameter_plan, request.neuron_reset_generation_ledger_payload
    )
    if ledger.initialization_event_identity_sha256 != (
        request.initialization_event_identity_sha256
    ):
        raise CanonicalReferenceError("neuron reset ledger initialization lineage mismatch")
    advanced_ledger = advance_neuron_reset_generation_ledger(
        parameter_plan, ledger, request.selected_coordinates
    )
    return (
        parameters,
        authenticated_state,
        ledger,
        advanced_ledger,
        specifications,
    )


def _reset_selections(
    parameter_plan: OptimizerParameterPlan,
    selected_coordinates: tuple[tuple[int, int], ...],
    prior_ledger: NeuronResetGenerationLedger,
    advanced_ledger: NeuronResetGenerationLedger,
) -> tuple[OptimizerResetSelection, ...]:
    prior_generations = {
        (entry.block_number, entry.intermediate_index): entry.neuron_reset_generation
        for entry in prior_ledger.neuron_reset_generation_entries
    }
    advanced_generations = {
        (entry.block_number, entry.intermediate_index): entry.neuron_reset_generation
        for entry in advanced_ledger.neuron_reset_generation_entries
    }
    selections: list[OptimizerResetSelection] = []
    for block_number, intermediate_index in selected_coordinates:
        coordinate = (block_number, intermediate_index)
        next_generation = advanced_generations[coordinate]
        if next_generation != prior_generations.get(coordinate, 0) + 1:
            raise CanonicalReferenceError(
                "reset generation must be authenticated prior generation plus one"
            )
        selections.append(
            OptimizerResetSelection(
                block_number=block_number,
                intermediate_index=intermediate_index,
                update_cohort_ordinal=intermediate_update_cohort_ordinal(
                    parameter_plan, block_number, intermediate_index
                ),
                neuron_reset_generation=next_generation,
            )
        )
    return tuple(selections)


def _reset_material_request(
    request: NeuronResetRequest,
    selections: tuple[OptimizerResetSelection, ...],
) -> OptimizerResetMaterialRequest:
    return OptimizerResetMaterialRequest(
        configuration_identity=request.configuration_identity,
        configuration_digest=request.configuration_digest,
        current_parameter_generation_id=request.current_parameter_generation_id,
        parameter_seed_identity=request.parameter_seed_identity,
        initialization_lineage_identity_sha256=request.initialization_event_identity_sha256,
        selections=selections,
        prng_semantics_id=request.prng_semantics_id,
    )


def _snapshot_reset_material_request(
    request: OptimizerResetMaterialRequest,
) -> OptimizerResetMaterialRequest:
    """Deep-copy the request value that remains authoritative across provider code."""

    return OptimizerResetMaterialRequest(
        configuration_identity=request.configuration_identity,
        configuration_digest=request.configuration_digest,
        current_parameter_generation_id=request.current_parameter_generation_id,
        parameter_seed_identity=request.parameter_seed_identity,
        initialization_lineage_identity_sha256=request.initialization_lineage_identity_sha256,
        selections=tuple(
            OptimizerResetSelection(
                block_number=selection.block_number,
                intermediate_index=selection.intermediate_index,
                update_cohort_ordinal=selection.update_cohort_ordinal,
                neuron_reset_generation=selection.neuron_reset_generation,
            )
            for selection in request.selections
        ),
        prng_semantics_id=request.prng_semantics_id,
    )


def _event_slice(
    specifications: Sequence[OptimizerParameterSpec],
    materialized: _AuthenticatedOptimizerResetSlice,
) -> NeuronResetEventSlice:
    selection = materialized.selection
    up_name, gate_name, down_name = block_weight_names(specifications, selection.block_number)
    return NeuronResetEventSlice(
        block_number=selection.block_number,
        intermediate_index=selection.intermediate_index,
        update_cohort_ordinal=selection.update_cohort_ordinal,
        neuron_reset_generation=selection.neuron_reset_generation,
        up_projection_row_sha256=reset_slice_sha256(up_name, materialized.up_projection_row),
        gate_projection_row_sha256=reset_slice_sha256(gate_name, materialized.gate_projection_row),
        down_projection_column_sha256=reset_slice_sha256(
            down_name, materialized.down_projection_column
        ),
    )


def _build_neuron_reset_event(
    *,
    optimizer_state: OptimizerState,
    request: NeuronResetRequest,
    specifications: Sequence[OptimizerParameterSpec],
    materialized_slices: tuple[_AuthenticatedOptimizerResetSlice, ...],
    post_ledger_sha256: str,
) -> NeuronResetEvent:
    event = NeuronResetEvent(
        action_identity_sha256=request.action_identity_sha256,
        initialization_event_identity_sha256=request.initialization_event_identity_sha256,
        policy_identity_sha256=request.policy_identity_sha256,
        parameter_seed=request.parameter_seed_identity,
        optimizer_variant=optimizer_state.optimizer_variant,
        consumed_versions=neuron_reset_event_versions(optimizer_state.optimizer_variant),
        selected_slices=tuple(_event_slice(specifications, value) for value in materialized_slices),
        pre_parameter_generation_id=optimizer_state.parameter_generation_id,
        post_parameter_generation_id=optimizer_state.parameter_generation_id,
        pre_neuron_reset_generation_ledger_sha256=(request.neuron_reset_generation_ledger_sha256),
        post_neuron_reset_generation_ledger_sha256=post_ledger_sha256,
    )
    return bind_neuron_reset_event_generation(event)


def _materialize_authenticated_reset_slices(
    *,
    parameter_plan: OptimizerParameterPlan,
    request: NeuronResetRequest,
    ledgers: tuple[NeuronResetGenerationLedger, NeuronResetGenerationLedger],
    specifications: Sequence[OptimizerParameterSpec],
    reset_material_provider: OptimizerResetMaterialProviderPort,
) -> tuple[_AuthenticatedOptimizerResetSlice, ...]:
    """Issue one authenticated material request and decode its complete result privately."""

    material_request = _reset_material_request(
        request,
        _reset_selections(parameter_plan, request.selected_coordinates, *ledgers),
    )
    authenticate_reset_material_request(
        parameter_plan=parameter_plan,
        current_parameter_generation_id=request.current_parameter_generation_id,
        request=material_request,
    )
    request_authority = _snapshot_reset_material_request(material_request)
    if not isinstance(reset_material_provider, OptimizerResetMaterialProviderPort):
        raise CanonicalReferenceError(
            "reset_material_provider must implement OptimizerResetMaterialProviderPort"
        )
    provider_result = reset_material_provider.materialize_reset_material(material_request)
    return authenticate_and_decode_reset_material(
        parameter_plan=parameter_plan,
        current_parameter_generation_id=request.current_parameter_generation_id,
        specifications=specifications,
        request=request_authority,
        result=provider_result,
    )


def reset_neurons(
    *,
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: OptimizerConfiguration,
    current: _CurrentOptimizerValues,
    request: NeuronResetRequest,
    ports: OptimizerNeuronResetPorts,
) -> NeuronResetResult:
    """Validate, derive, reset, and publish one provider-neutral atomic candidate."""

    ports = _snapshot_neuron_reset_ports(ports)
    optimizer_configuration = _validated_optimizer_configuration(optimizer_configuration)
    request = _snapshot_neuron_reset_request(request)
    authenticated = _authenticate_request(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        current=current,
        request=request,
        parameter_registry_port=ports.parameter_registry_port,
    )
    parameters, authenticated_state, prior_ledger, advanced_ledger, specifications = authenticated
    optimizer_state = authenticated_state.optimizer_state
    materialized_slices = _materialize_authenticated_reset_slices(
        parameter_plan=parameter_plan,
        request=request,
        ledgers=(prior_ledger, advanced_ledger),
        specifications=specifications,
        reset_material_provider=ports.reset_material_provider,
    )
    next_parameters, next_first, next_second, next_ages = apply_private_resets(
        logical_state=(
            parameters,
            authenticated_state.first_moment,
            authenticated_state.second_moment,
        ),
        cohort_ages=authenticated_state.cohort_ages,
        materialized_slices=materialized_slices,
        specifications=specifications,
    )
    post_ledger_payload = encode_neuron_reset_generation_ledger(parameter_plan, advanced_ledger)
    post_ledger_digest = neuron_reset_generation_ledger_sha256(post_ledger_payload)
    event = _build_neuron_reset_event(
        optimizer_state=optimizer_state,
        request=request,
        specifications=specifications,
        materialized_slices=materialized_slices,
        post_ledger_sha256=post_ledger_digest,
    )
    post_generation = event.post_parameter_generation_id
    validated_parameters = publish_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=next_parameters,
        registry_port=ports.parameter_registry_port,
        generation=post_generation,
    )
    if post_generation == optimizer_state.parameter_generation_id:
        raise CanonicalReferenceError("neuron reset did not advance parameter_generation_id")
    reset_cohorts = frozenset(
        value.selection.update_cohort_ordinal for value in materialized_slices
    )
    next_state = _build_reset_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer_configuration,
        optimizer_state=optimizer_state,
        post_generation=post_generation,
        next_values=(next_first, next_second, next_ages, reset_cohorts),
    )
    validate_neuron_reset_generation_ledger(parameter_plan, advanced_ledger)
    event_payload = encode_neuron_reset_event(event)
    return NeuronResetResult(
        parameter_registry=validated_parameters,
        optimizer_state=next_state,
        neuron_reset_generation_ledger=advanced_ledger,
        neuron_reset_generation_ledger_payload=post_ledger_payload,
        neuron_reset_generation_ledger_sha256=post_ledger_digest,
        event=event,
        event_payload=event_payload,
        event_sha256=neuron_reset_event_sha256(event_payload),
    )
