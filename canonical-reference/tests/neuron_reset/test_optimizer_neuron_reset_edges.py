"""Closed-domain and atomicity edges for optimizer neuron reset."""

from collections.abc import Callable, Mapping
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
import rfc8785

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import initialize_parameters
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import intermediate_update_cohort_ordinal
from kamerton_canonical.optimizer.neuron_reset import neuron_reset
from kamerton_canonical.optimizer.neuron_reset import neuron_reset_event as event_module
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    OptimizerNeuronResetPorts,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_event import (
    NeuronResetEvent,
    NeuronResetEventSlice,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    NeuronResetGenerationLedger,
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_material import (
    authenticate_reset_material_request,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    OptimizerResetMaterialError,
    OptimizerResetMaterialProviderPort,
    OptimizerResetMaterialRequest,
    OptimizerResetSelection,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update.core import OptimizerState
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import create_state
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_reset_material import (
    canonical_optimizer_reset_material_provider,
)
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_configuration_authority,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.configuration.optimizer_configuration_support import (
    adamw32_optimizer_configuration as _optimizer,
)
from tests.neuron_reset.reset_configuration_support import reset_configuration_record

_SHA, _OTHER_SHA = "a" * 64, "b" * 64


class _ForeignString(str):
    pass


class _ForeignPorts(OptimizerNeuronResetPorts):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
    pass


type _ExternalStringAuthority = Literal[
    "configuration_identity", "configuration_digest", "prng_semantics_id"
]


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=2,
        intermediate_width=2,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _configuration_record(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> ConfigurationRecord:
    return reset_configuration_record(
        graph, optimizer, configuration_id="optimizer_neuron_reset_edges"
    )


def _event_slice() -> NeuronResetEventSlice:
    return NeuronResetEventSlice(
        block_number=0,
        intermediate_index=0,
        update_cohort_ordinal=0,
        neuron_reset_generation=1,
        up_projection_row_sha256=_SHA,
        gate_projection_row_sha256=_SHA,
        down_projection_column_sha256=_SHA,
    )


def _provider(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> OptimizerResetMaterialProviderPort:
    configuration = _configuration_record(graph, optimizer)
    return canonical_optimizer_reset_material_provider(
        authority=produced_optimizer_reset_authority(configuration),
    )


def _event() -> NeuronResetEvent:
    return NeuronResetEvent(
        action_identity_sha256=_SHA,
        initialization_event_identity_sha256=_SHA,
        policy_identity_sha256=None,
        parameter_seed="0x0000000000000001",
        optimizer_variant="adamw32",
        selected_slices=(_event_slice(),),
        pre_parameter_generation_id=_SHA,
        post_parameter_generation_id=_SHA,
        pre_neuron_reset_generation_ledger_sha256=_SHA,
        post_neuron_reset_generation_ledger_sha256=_SHA,
    )


def _request(
    graph: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    state: OptimizerState,
    *,
    ledger_payload: bytes,
    selected_coordinates: tuple[tuple[int, int], ...] = ((0, 0),),
) -> NeuronResetRequest:
    configuration = _configuration_record(graph, optimizer)
    _, _, configuration_digest = produced_configuration_authority(configuration)
    _, _, initialization_digest = produced_initialization_record_authority(configuration)
    return NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration_digest,
        current_parameter_generation_id=state.parameter_generation_id,
        parameter_seed_identity=f"0x{authenticated_initialization_input().parameter_seed:016x}",
        selected_coordinates=selected_coordinates,
        neuron_reset_generation_ledger_payload=ledger_payload,
        neuron_reset_generation_ledger_sha256=(
            neuron_reset_generation_ledger_sha256(ledger_payload)
        ),
        initialization_event_identity_sha256=initialization_digest,
        action_identity_sha256=_SHA,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


def _valid_inputs() -> tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    Mapping[str, FloatTensor],
    OptimizerState,
    NeuronResetRequest,
]:
    graph = _graph()
    optimizer = _optimizer()
    parameters = initialize_parameters(graph, authenticated_initialization_input())
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    _, _, initialization_digest = produced_initialization_record_authority(
        _configuration_record(graph, optimizer)
    )
    ledger = create_neuron_reset_generation_ledger_root(initialization_digest)
    payload = encode_neuron_reset_generation_ledger(plan_parameter_shapes(graph), ledger)
    return (
        graph,
        optimizer,
        parameters,
        state,
        _request(graph, optimizer, state, ledger_payload=payload),
    )


def _closed_domain_operations() -> tuple[Callable[[], object], ...]:
    selected = _event_slice()
    event = _event()
    graph, optimizer, parameters, state, request = _valid_inputs()
    return (
        lambda: event_module._require_sha256("", "edge"),
        lambda: replace(selected, block_number=True),
        lambda: replace(selected, neuron_reset_generation=0),
        lambda: replace(event, parameter_seed="invalid"),
        lambda: replace(event, optimizer_variant=cast(Any, "invalid")),
        lambda: replace(event, selected_slices=()),
        lambda: replace(event, selected_slices=(cast(NeuronResetEventSlice, object()),)),
        lambda: replace(event, selected_slices=(selected, selected)),
        lambda: event_module.encode_neuron_reset_event(cast(NeuronResetEvent, object())),
        lambda: event_module.neuron_reset_event_sha256(cast(bytes, object())),
        lambda: neuron_reset._authenticate_request(
            parameter_plan=cast(Any, object()),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=request,
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        ),
        lambda: neuron_reset._authenticate_request(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=cast(OptimizerConfiguration, object()),
            current=(parameters, state),
            request=request,
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        ),
        lambda: neuron_reset._authenticate_request(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=cast(NeuronResetRequest, object()),
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        ),
    )


def test_should_refuse_invalid_neuron_reset_edges_when_closed_domains_are_enforced() -> None:
    # Given: malformed neuron reset identities, records, and exact API inputs
    operations = _closed_domain_operations()
    # When: each closed boundary is invoked
    # Then: every invalid edge is refused without partial mutation
    for operation in operations:
        with pytest.raises(CanonicalReferenceError):
            operation()


def test_should_translate_canonicalization_failure_when_event_json_is_unrepresentable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid event and a canonical encoder that refuses its representation
    event = _event()

    def refuse_canonical_json(_value: object) -> bytes:
        raise rfc8785.CanonicalizationError("edge")

    monkeypatch.setattr(rfc8785, "dumps", refuse_canonical_json)
    # When: the event is encoded
    # Then: the representation failure is translated to the configuration boundary
    with pytest.raises(CanonicalReferenceError, match="cannot be represented"):
        event_module.encode_neuron_reset_event(event)


def test_should_refuse_a_lineage_mismatch_when_authenticated_ledger_is_foreign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: valid state and an authenticated ledger whose decoded lineage differs
    graph, optimizer, parameters, state, request = _valid_inputs()
    ledger = cast(
        NeuronResetGenerationLedger,
        SimpleNamespace(initialization_event_identity_sha256=_OTHER_SHA),
    )

    def decoded_foreign_ledger(
        _parameter_plan: object, _payload: bytes
    ) -> NeuronResetGenerationLedger:
        return ledger

    monkeypatch.setattr(
        neuron_reset, "decode_neuron_reset_generation_ledger", decoded_foreign_ledger
    )
    # When: request authentication binds the ledger leaf
    # Then: the foreign initialization lineage is refused before optimizer mutation
    with pytest.raises(CanonicalReferenceError, match="initialization lineage mismatch"):
        neuron_reset._authenticate_request(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=request,
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        )


@pytest.mark.parametrize(
    "field",
    ("configuration_identity", "configuration_digest", "prng_semantics_id"),
    ids=("configuration_identity", "configuration_digest", "prng_semantics_id"),
)
def test_should_refuse_foreign_string_subclasses_when_external_authorities_are_authenticated(
    field: _ExternalStringAuthority,
) -> None:
    # Given: a valid external authority replaced by an equal-valued string subclass
    graph, optimizer, parameters, state, request = _valid_inputs()
    if field == "configuration_identity":
        malformed = replace(
            request,
            configuration_identity=_ForeignString(request.configuration_identity),
        )
    elif field == "configuration_digest":
        malformed = replace(
            request,
            configuration_digest=_ForeignString(request.configuration_digest),
        )
    else:
        malformed = replace(request, prng_semantics_id=_ForeignString(request.prng_semantics_id))
    # When: the transaction authenticates authorities before any provider call
    # Then: equality cannot launder a foreign runtime type across the boundary
    with pytest.raises(CanonicalReferenceError):
        neuron_reset.reset_neurons(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=malformed,
            ports=OptimizerNeuronResetPorts(
                parameter_registry_port=canonical_optimizer_parameter_registry_port(),
                reset_material_provider=_provider(graph, optimizer),
            ),
        )


def test_should_refuse_malformed_later_selection_when_ordered_inventory_is_authenticated() -> None:
    # Given: one valid selection followed by a foreign coordinate value
    graph, _, _, state, request = _valid_inputs()
    plan = plan_parameter_shapes(graph)
    first = OptimizerResetSelection(
        block_number=0,
        intermediate_index=0,
        update_cohort_ordinal=intermediate_update_cohort_ordinal(plan, 0, 0),
        neuron_reset_generation=1,
    )
    malformed = OptimizerResetSelection(
        block_number=cast(int, "0"),
        intermediate_index=1,
        update_cohort_ordinal=intermediate_update_cohort_ordinal(plan, 0, 1),
        neuron_reset_generation=1,
    )
    material_request = OptimizerResetMaterialRequest(
        configuration_identity=request.configuration_identity,
        configuration_digest=request.configuration_digest,
        current_parameter_generation_id=request.current_parameter_generation_id,
        parameter_seed_identity=request.parameter_seed_identity,
        initialization_lineage_identity_sha256=(request.initialization_event_identity_sha256),
        selections=(first, malformed),
        prng_semantics_id=request.prng_semantics_id,
    )
    # When: the ordered selection inventory is authenticated
    # Then: the foreign coordinate is translated at the boundary, never compared
    with pytest.raises(OptimizerResetMaterialError, match="outside the plan"):
        authenticate_reset_material_request(
            parameter_plan=plan,
            current_parameter_generation_id=state.parameter_generation_id,
            request=material_request,
        )


@pytest.mark.parametrize("foreign", (object(), SimpleNamespace()), ids=("foreign0", "foreign1"))
def test_should_refuse_foreign_port_records_when_dependencies_are_bound(foreign: object) -> None:
    # Given: valid transaction inputs and a foreign object in the dependency-record slot
    graph, optimizer, parameters, state, request = _valid_inputs()
    # When: the transaction authenticates the named consumer-owned seams
    # Then: no structurally similar or unrelated record is destructured
    with pytest.raises(CanonicalReferenceError, match="exact OptimizerNeuronResetPorts"):
        neuron_reset.reset_neurons(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=request,
            ports=cast(OptimizerNeuronResetPorts, foreign),
        )


def test_should_refuse_subclassed_port_record_when_dependencies_are_bound() -> None:
    # Given: an equal-field subclass around otherwise valid provider seams
    graph, optimizer, parameters, state, request = _valid_inputs()
    foreign = _ForeignPorts(
        parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        reset_material_provider=_provider(graph, optimizer),
    )
    # When: the exact record boundary is authenticated
    # Then: inheritance cannot smuggle an unreviewed dependency record into the core
    with pytest.raises(CanonicalReferenceError, match="exact OptimizerNeuronResetPorts"):
        neuron_reset.reset_neurons(
            parameter_plan=plan_parameter_shapes(graph),
            optimizer_configuration=optimizer,
            current=(parameters, state),
            request=request,
            ports=foreign,
        )
