"""Focused atomic neuron reset transaction behavior and refusal tests."""

import hashlib
import json
from collections.abc import Mapping
from copy import replace
from typing import cast

import numpy as np
import rfc8785

import kamerton_canonical.optimizer.neuron_reset.neuron_reset as neuron_reset_module
from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.data_type import FloatTensor
from kamerton_canonical.engine import (
    GradientRegistry,
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    block_prefix,
    initialize_parameters,
    materialize_neuron_reset_weights,
    parameter_specs,
    validate_parameters,
)
from kamerton_canonical.optimizer.cohorts import (
    ALL_COHORTS_ACTIVE,
    intermediate_update_cohort_ordinal,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset import (
    NeuronResetRequest,
    NeuronResetResult,
)
from kamerton_canonical.optimizer.neuron_reset.neuron_reset_ledger import (
    create_neuron_reset_generation_ledger_root,
    encode_neuron_reset_generation_ledger,
    neuron_reset_generation_ledger_sha256,
)
from kamerton_canonical.optimizer.ports import (
    OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
    optimizer_reset_prng_semantics_id,
)
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    OptimizerState,
    OptimizerStepRequest,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition import optimizer_composition
from tests.configuration.configuration_authority_support import (
    authenticated_initialization_input,
    produced_configuration_authority,
    produced_initialization_record_authority,
    produced_optimizer_reset_authority,
)
from tests.neuron_reset.reset_configuration_support import (
    reset_configuration_record,
    reset_optimizer,
)
from tests.neuron_reset.reset_configuration_support import reset_graph as _graph

type Registry = dict[str, FloatTensor]
type Context = tuple[
    ModelConfiguration,
    OptimizerConfiguration,
    Mapping[str, FloatTensor],
    OptimizerState,
    bytes,
    str,
]

_ACTION_IDENTITY = "02" * 32
_SECOND_ACTION_IDENTITY = "03" * 32
_MAXIMUM_NEURON_RESET_GENERATION = 30_023_997
_REPEATED_GENERATION = 2
# Seed 0x123, block 0, intermediate 1, generation 1; each fp32 slice has extent 2.
_EXPECTED_UP_RESET_BYTES = bytes.fromhex("73c1b93fc21e93bf")
_EXPECTED_GATE_RESET_BYTES = bytes.fromhex("62540bbeb56c10bf")
_EXPECTED_DOWN_RESET_BYTES = bytes.fromhex("ef3a543f751d6e3e")
_EXPECTED_UP_RESET_SHA256 = "57896ff9cdea09454e41bca787f75c0500543e0604ceb90bf97d5f1b1e6fc313"
_EXPECTED_GATE_RESET_SHA256 = "ede9f458ce62b9f98739ed80abcd10410a8818cba355e4e57143fd9c7348d77c"
_EXPECTED_DOWN_RESET_SHA256 = "f07e39a3a26431a424a64aba322920b7aea484ea336de4512fc100185884c3f7"


def _optimizer(variant: OptimizerVariant = "adamw32") -> OptimizerConfiguration:
    return reset_optimizer(variant)


def _configuration_record(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> ConfigurationRecord:
    return reset_configuration_record(graph, optimizer, configuration_id="neuron_reset_transaction")


def _constant_registry(graph: ModelConfiguration, value: float) -> Registry:
    return {
        spec.name: np.full(spec.shape, value, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _initialization_authority(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> tuple[bytes, int, str]:
    return produced_initialization_record_authority(
        _configuration_record(graph, optimizer), parameter_seed=0x123
    )


def _root_payload(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration
) -> tuple[bytes, str]:
    _, _, initialization_digest = _initialization_authority(graph, optimizer)
    root = create_neuron_reset_generation_ledger_root(initialization_digest)
    payload = encode_neuron_reset_generation_ledger(plan_parameter_shapes(graph), root)
    return payload, neuron_reset_generation_ledger_sha256(payload)


def _context(*, applied: bool = False, q8: bool = False) -> Context:
    graph = _graph(q8=q8)
    variant: OptimizerVariant = "hybrid_blockwise_adamw8bit" if q8 else "adamw32"
    optimizer = _optimizer(variant)
    parameters: Mapping[str, FloatTensor] = (
        _constant_registry(graph, 0.25)
        if q8
        else initialize_parameters(graph, authenticated_initialization_input(0x123))
    )
    state = optimizer_composition.create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    if applied:
        step = optimizer_composition.apply_step(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=_constant_registry(graph, 0.25),
                    source_parameter_generation_id=state.parameter_generation_id,
                ),
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        parameters, state = step.parameter_registry, step.optimizer_state
    ledger_payload, ledger_sha256 = _root_payload(graph, optimizer)
    return graph, optimizer, parameters, state, ledger_payload, ledger_sha256


def _request(
    context: Context,
    *,
    selected_coordinates: tuple[tuple[int, int], ...] = ((0, 1),),
    state: OptimizerState | None = None,
    ledger_payload: bytes | None = None,
    ledger_sha256: str | None = None,
) -> NeuronResetRequest:
    graph, optimizer, _, current_state, current_payload, current_sha256 = context
    request_state = current_state if state is None else state
    _, _, configuration_digest = produced_configuration_authority(
        _configuration_record(graph, optimizer)
    )
    _, _, initialization_digest = _initialization_authority(graph, optimizer)
    return NeuronResetRequest(
        configuration_identity=OPTIMIZER_RESET_CONFIGURATION_IDENTITY,
        configuration_digest=configuration_digest,
        current_parameter_generation_id=request_state.parameter_generation_id,
        parameter_seed_identity=f"0x{authenticated_initialization_input(0x123).parameter_seed:016x}",
        selected_coordinates=selected_coordinates,
        neuron_reset_generation_ledger_payload=(
            current_payload if ledger_payload is None else ledger_payload
        ),
        neuron_reset_generation_ledger_sha256=(
            current_sha256 if ledger_sha256 is None else ledger_sha256
        ),
        initialization_event_identity_sha256=initialization_digest,
        action_identity_sha256=_ACTION_IDENTITY,
        policy_identity_sha256=None,
        prng_semantics_id=optimizer_reset_prng_semantics_id(),
    )


def _runner_reset_neurons(context: Context, request: NeuronResetRequest) -> NeuronResetResult:
    graph, optimizer, parameters, state, *_ = context
    return optimizer_composition.reset_neurons(
        authority=produced_optimizer_reset_authority(
            _configuration_record(graph, optimizer), parameter_seed=0x123
        ),
        current=(parameters, state),
        request=request,
    )


def _adam_snapshot(context: Context, request: NeuronResetRequest) -> tuple[bytes, ...]:
    parameters, state = context[2], context[3]
    payload = state.payload
    assert type(payload) is AdamW32Payload
    return (
        *(tensor.tobytes(order="C") for tensor in parameters.values()),
        *(tensor.tobytes(order="C") for tensor in payload.first_moment.values()),
        *(tensor.tobytes(order="C") for tensor in payload.second_moment.values()),
        state.cohort_ages.first_beta_product.tobytes(order="C"),
        state.cohort_ages.second_beta_product.tobytes(order="C"),
        state.parameter_generation_id.encode("ascii"),
        state.cohort_ages.update_count.to_bytes(8, "little"),
        request.neuron_reset_generation_ledger_payload,
    )


def _assert_event_binding(
    result: neuron_reset_module.NeuronResetResult,
    reset: NeuronResetWeightSlices,
    parameter_names: tuple[str, str, str],
    ordinal: int,
    initialization_digest: str,
) -> None:
    assert parameter_names == (
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
    )
    for actual_slice, expected_bytes in (
        (reset.up_projection_row, _EXPECTED_UP_RESET_BYTES),
        (reset.gate_projection_row, _EXPECTED_GATE_RESET_BYTES),
        (reset.down_projection_column, _EXPECTED_DOWN_RESET_BYTES),
    ):
        assert actual_slice.shape == (2,)
        assert actual_slice.astype("<f4", copy=False).tobytes(order="C") == expected_bytes
    event_slice = result.event.selected_slices[0]
    assert event_slice.update_cohort_ordinal == ordinal and event_slice.neuron_reset_generation == 1
    assert event_slice.up_projection_row_sha256 == _EXPECTED_UP_RESET_SHA256
    assert event_slice.gate_projection_row_sha256 == _EXPECTED_GATE_RESET_SHA256
    assert event_slice.down_projection_column_sha256 == _EXPECTED_DOWN_RESET_SHA256
    assert result.event.initialization_event_identity_sha256 == initialization_digest
    assert result.event.parameter_seed == "0x0000000000000123"
    event_document = cast(dict[str, object], json.loads(result.event_payload))
    assert {
        name: event_document[name]
        for name in ("spec_versions", "file_format_versions", "protocol_versions")
    } == result.event.consumed_versions.document()
    assert not result.event_payload.endswith(b"\n")
    assert hashlib.sha256(result.event_payload).hexdigest() == result.event_sha256


def test_should_reset_complete_slice_and_preserve_peers_when_transaction_commits() -> None:
    # Given: one fully active apply has populated every AdamW32 moment and product
    context = _context(applied=True)
    graph, optimizer, parameters, state, _, _ = context
    validated_parameters = validate_parameters(graph, parameters)
    before_first, before_second = optimizer_composition.validate_optimizer_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=validated_parameters,
        optimizer_state=state,
    )
    reset = materialize_neuron_reset_weights(
        configuration=graph,
        initialization_input=authenticated_initialization_input(0x123),
        slice_address=NeuronResetSliceAddress(
            block_number=0, intermediate_index=1, neuron_reset_generation=1
        ),
    )
    # When: the explicit coordinate resets from the authenticated empty ledger
    result = _runner_reset_neurons(context, _request(context))
    # Then: exactly three parameter and both moment slices reset, while every peer is retained
    prefix = block_prefix(0)
    up_name = f"{prefix}.up_projection.weight"
    gate_name = f"{prefix}.gate_projection.weight"
    down_name = f"{prefix}.down_projection.weight"
    expected_parameters = {name: tensor.copy() for name, tensor in parameters.items()}
    expected_first = {name: tensor.copy() for name, tensor in before_first.items()}
    expected_second = {name: tensor.copy() for name, tensor in before_second.items()}
    expected_parameters[up_name][1, :] = reset.up_projection_row
    expected_parameters[gate_name][1, :] = reset.gate_projection_row
    expected_parameters[down_name][:, 1] = reset.down_projection_column
    for moments in (expected_first, expected_second):
        moments[up_name][1, :] = np.float32(0.0)
        moments[gate_name][1, :] = np.float32(0.0)
        moments[down_name][:, 1] = np.float32(0.0)
    for name, expected_tensor in expected_parameters.items():
        assert np.array_equal(result.parameter_registry[name], expected_tensor)
    result_parameters = validate_parameters(graph, result.parameter_registry)
    result_first, result_second = optimizer_composition.validate_optimizer_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=result_parameters,
        optimizer_state=result.optimizer_state,
    )
    for actual_moments, expected_moments in (
        (result_first, expected_first),
        (result_second, expected_second),
    ):
        for name in expected_moments:
            assert np.array_equal(actual_moments[name], expected_moments[name])
    ordinal = intermediate_update_cohort_ordinal(plan_parameter_shapes(graph), 0, 1)
    expected_first_product = state.cohort_ages.first_beta_product.copy()
    expected_second_product = state.cohort_ages.second_beta_product.copy()
    expected_first_product[ordinal] = np.float32(1.0)
    expected_second_product[ordinal] = np.float32(1.0)
    assert np.array_equal(
        result.optimizer_state.cohort_ages.first_beta_product, expected_first_product
    )
    assert np.array_equal(
        result.optimizer_state.cohort_ages.second_beta_product, expected_second_product
    )
    assert result.optimizer_state.cohort_ages.update_count == state.cohort_ages.update_count
    assert result.optimizer_state.parameter_generation_id != state.parameter_generation_id
    # And: the event binds the accepted identities, derived ordinal/count, and exact slice bytes
    _, _, initialization_digest = _initialization_authority(graph, optimizer)
    _assert_event_binding(
        result,
        reset,
        (up_name, gate_name, down_name),
        ordinal,
        initialization_digest,
    )


def test_should_derive_generation_one_then_two_when_same_slice_repeats() -> None:
    # Given: the same slice has one committed neuron reset generation
    context = _context()
    graph, optimizer, _, _, _, _ = context
    first = _runner_reset_neurons(context, _request(context))
    projection = json.loads(first.event_payload)
    published_generation = projection.pop("post_parameter_generation_id")
    expected_generation = hashlib.sha256(
        b"kamerton.canonical.reset-generation/v1\0" + rfc8785.dumps(projection)
    ).hexdigest()
    assert published_generation == expected_generation
    assert first.optimizer_state.parameter_generation_id == expected_generation
    first_ledger_payload = first.neuron_reset_generation_ledger_payload
    # When: a second action consumes that exact returned state and ledger
    second_context: Context = (
        graph,
        optimizer,
        first.parameter_registry,
        first.optimizer_state,
        first.neuron_reset_generation_ledger_payload,
        first.neuron_reset_generation_ledger_sha256,
    )
    second = _runner_reset_neurons(
        second_context,
        replace(_request(second_context), action_identity_sha256=_SECOND_ACTION_IDENTITY),
    )
    # Then: ledger and event agree on 1 then 2 and the first immutable result is unchanged
    first_entry = first.neuron_reset_generation_ledger.neuron_reset_generation_entries[0]
    second_entry = second.neuron_reset_generation_ledger.neuron_reset_generation_entries[0]
    assert (
        first_entry.neuron_reset_generation
        == first.event.selected_slices[0].neuron_reset_generation
        == 1
    )
    assert (
        second_entry.neuron_reset_generation
        == second.event.selected_slices[0].neuron_reset_generation
        == _REPEATED_GENERATION
    )
    assert first.neuron_reset_generation_ledger_payload == first_ledger_payload
    assert second.event.pre_parameter_generation_id == first.optimizer_state.parameter_generation_id
    assert (
        second.event.pre_neuron_reset_generation_ledger_sha256
        == first.neuron_reset_generation_ledger_sha256
    )
    assert (
        second.event.post_neuron_reset_generation_ledger_sha256
        == second.neuron_reset_generation_ledger_sha256
    )
