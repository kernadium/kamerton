"""Request-local complete-cohort freeze and unfreeze controls."""

from collections.abc import Mapping
from dataclasses import replace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    plan_parameter_shapes,
)
from kamerton_canonical.engine import (
    GradientRegistry,
    ParameterRole,
    ParameterSpec,
    parameter_specs,
)
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import (
    ALL_COHORTS_ACTIVE,
    FreezeSelection,
    cohort_count,
    frozen_cohort_ordinals,
    intermediate_update_cohort_ordinal,
    optimizer_cohort_layout,
    update_cohort_ordinal,
)
from kamerton_canonical.optimizer.state_persistence.codec import BlockwiseMomentEncoding
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
    OptimizerState,
    OptimizerStepRequest,
    OptimizerStepResult,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)

type FloatTensor = NDArray[np.float32]
type Registry = dict[str, FloatTensor]

_TWO_APPLIES = 2


class _ForeignString(str):
    pass


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _q8_graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=64,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


def _optimizer(optimizer_variant: OptimizerVariant = "adamw32") -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant=optimizer_variant,
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _registry(graph: ModelConfiguration, value: float) -> Registry:
    return {
        spec.name: np.full(spec.shape, value, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _apply(
    graph: ModelConfiguration,
    parameters: Mapping[str, FloatTensor],
    gradients: Mapping[str, FloatTensor],
    state: OptimizerState,
    selection: FreezeSelection,
) -> OptimizerStepResult:
    return apply_step(
        graph_configuration=graph,
        optimizer_configuration=_optimizer(state.optimizer_variant),
        request=OptimizerStepRequest(
            phase_context=OptimizerOnlyContext(),
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=gradients,
                source_parameter_generation_id=state.parameter_generation_id,
            ),
            optimizer_state=state,
            freeze_selection=selection,
        ),
    )


def _owned_mask(
    graph: ModelConfiguration, spec: ParameterSpec, selected_ordinal: int
) -> NDArray[np.bool_]:
    layout = optimizer_cohort_layout(plan_parameter_shapes(graph))
    return np.fromiter(
        (
            update_cohort_ordinal(layout, spec, element_number) == selected_ordinal
            for element_number in range(np.prod(spec.shape))
        ),
        dtype=np.bool_,
        count=int(np.prod(spec.shape)),
    ).reshape(spec.shape)


@pytest.mark.parametrize(
    "ordinal_texts",
    (
        pytest.param(("01",), id="leading-zero"),
        pytest.param(("+1",), id="plus-sign"),
        pytest.param(("\N{ARABIC-INDIC DIGIT ONE}",), id="non-ascii-digit"),
        pytest.param(("2", "1"), id="unsorted"),
        pytest.param(("1", "1"), id="duplicate"),
        pytest.param(("11",), id="out-of-range"),
    ),
)
def test_should_refuse_noncanonical_freeze_selection_when_decoding_wire_ordinals(
    ordinal_texts: tuple[str, ...],
) -> None:
    # Given: an exact freeze-selection object with an invalid decimal-string inventory
    selection = FreezeSelection(update_cohort_ordinals=ordinal_texts)

    # When: the selection is decoded against a graph with eleven cohorts
    # Then: it refuses rather than sorting, deduplicating, defaulting, or truncating
    with pytest.raises(CanonicalReferenceError):
        frozen_cohort_ordinals(plan_parameter_shapes(_graph()), selection)


def test_should_refuse_equal_valued_string_subclass_when_decoding_freeze_ordinals() -> None:
    # Given: a decimal value whose equality hides a foreign runtime string type
    selection = FreezeSelection(update_cohort_ordinals=(_ForeignString("1"),))
    # When: the selection boundary authenticates the wire ordinal
    # Then: only an exact immutable string is admitted
    with pytest.raises(CanonicalReferenceError, match="canonical unsigned-decimal"):
        frozen_cohort_ordinals(plan_parameter_shapes(_graph()), selection)


def test_should_decode_all_active_and_sorted_ordinals_when_selection_is_valid() -> None:
    # Given: the explicit empty selection and a sorted pair of complete cohort ordinals
    graph = _graph()
    parameter_plan = plan_parameter_shapes(graph)

    # When: both request-local selections are decoded
    all_active = frozen_cohort_ordinals(parameter_plan, ALL_COHORTS_ACTIVE)
    selected = frozen_cohort_ordinals(
        parameter_plan, FreezeSelection(update_cohort_ordinals=("4", "6"))
    )

    # Then: empty means all active and the nonempty selection preserves its exact set
    assert all_active == frozenset()
    assert selected == frozenset((4, 6))


def test_should_preserve_only_complete_owned_slices_when_one_intermediate_cohort_is_frozen() -> (
    None
):
    # Given: identical fresh transactions with block zero, intermediate one (ordinal five) selected
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph, 0.25)
    gradients = _registry(graph, 0.5)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    selected_ordinal = 5

    # When: one transaction freezes it and the control transaction keeps all cohorts active
    frozen = _apply(
        graph,
        parameters,
        gradients,
        state,
        FreezeSelection(update_cohort_ordinals=(str(selected_ordinal),)),
    )
    active = _apply(graph, parameters, gradients, state, ALL_COHORTS_ACTIVE)
    frozen_payload = cast(AdamW32Payload, frozen.optimizer_state.payload)

    # Then: exactly its up row, gate row, and down column retain parameters and moments
    for spec in parameter_specs(graph):
        owned = _owned_mask(graph, spec, selected_ordinal)
        np.testing.assert_array_equal(
            frozen.parameter_registry[spec.name][owned], parameters[spec.name][owned]
        )
        np.testing.assert_array_equal(
            frozen_payload.first_moment[spec.name][owned], np.float32(0.0)
        )
        np.testing.assert_array_equal(
            frozen_payload.second_moment[spec.name][owned], np.float32(0.0)
        )
        np.testing.assert_array_equal(
            frozen.parameter_registry[spec.name][~owned],
            active.parameter_registry[spec.name][~owned],
        )
    ages = frozen.optimizer_state.cohort_ages
    assert ages.update_count == 1
    assert ages.first_beta_product[selected_ordinal] == np.float32(1.0)
    assert ages.second_beta_product[selected_ordinal] == np.float32(1.0)
    np.testing.assert_array_equal(
        np.delete(ages.first_beta_product, selected_ordinal),
        np.full(
            cohort_count(plan_parameter_shapes(graph)) - 1,
            np.float32(optimizer.beta_one),
            dtype=np.float32,
        ),
    )


def test_should_resume_from_retained_age_without_catchup_when_selection_clears_to_all_active() -> (
    None
):
    # Given: a selected cohort that skips the first apply and an all-active one-apply control
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph, 0.25)
    gradients = _registry(graph, 0.5)
    initial = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    selected_ordinal = 5
    frozen = _apply(
        graph,
        parameters,
        gradients,
        initial,
        FreezeSelection(update_cohort_ordinals=(str(selected_ordinal),)),
    )
    control = _apply(graph, parameters, gradients, initial, ALL_COHORTS_ACTIVE)

    # When: the next authenticated request clears the selection to explicit all-active
    resumed = _apply(
        graph,
        frozen.parameter_registry,
        gradients,
        frozen.optimizer_state,
        ALL_COHORTS_ACTIVE,
    )

    # Then: selected slices equal their first active update and age exactly once
    for spec in parameter_specs(graph):
        owned = _owned_mask(graph, spec, selected_ordinal)
        np.testing.assert_array_equal(
            resumed.parameter_registry[spec.name][owned],
            control.parameter_registry[spec.name][owned],
        )
    ages = resumed.optimizer_state.cohort_ages
    assert ages.update_count == _TWO_APPLIES
    assert ages.first_beta_product[selected_ordinal] == np.float32(optimizer.beta_one)
    assert ages.second_beta_product[selected_ordinal] == np.float32(optimizer.beta_two)


def test_should_keep_fully_frozen_q8_blocks_byte_identical_when_other_blocks_update() -> None:
    # Given: a hybrid state with admissible noncanonical bytes in one wholly freezable q8 block
    graph = _q8_graph()
    optimizer = _optimizer("hybrid_blockwise_adamw8bit")
    parameters = _registry(graph, 0.25)
    gradients = _registry(graph, 0.5)
    initial = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    first = _apply(graph, parameters, gradients, initial, ALL_COHORTS_ACTIVE)
    first_payload = cast(HybridBlockwiseAdamW8bitPayload, first.optimizer_state.payload)
    parameter_name = "blocks.00000000.up_projection.weight"
    prior_second = cast(BlockwiseMomentEncoding, first_payload.second_moment[parameter_name])
    admissible_codes = prior_second.moment_code.copy()
    admissible_scales = prior_second.moment_scale.copy()
    admissible_codes.reshape(-1)[:512] = np.uint8(1)
    admissible_codes.reshape(-1)[0:512:256] = np.uint8(255)
    admissible_scales[:2] = np.nextafter(np.float32(0.0), np.float32(1.0))
    admissible_second = BlockwiseMomentEncoding(
        kind="unsigned_second_moment",
        moment_code=admissible_codes,
        moment_scale=admissible_scales,
    )
    second_moments = dict(first_payload.second_moment)
    second_moments[parameter_name] = admissible_second
    first_payload = replace(first_payload, second_moment=second_moments)
    first = replace(
        first,
        optimizer_state=replace(first.optimizer_state, payload=first_payload),
    )
    selected_ordinals = tuple(str(128 + offset) for offset in range(5))
    # When: the next request freezes the first five rows and updates every other cohort
    second = _apply(
        graph,
        first.parameter_registry,
        gradients,
        first.optimizer_state,
        FreezeSelection(update_cohort_ordinals=selected_ordinals),
    )
    second_payload = cast(HybridBlockwiseAdamW8bitPayload, second.optimizer_state.payload)
    # Then: every wholly frozen q8 block retains bytes while the adjacent mixed block is re-encoded
    np.testing.assert_array_equal(
        second.parameter_registry[parameter_name][:5], first.parameter_registry[parameter_name][:5]
    )
    second_encoding = cast(BlockwiseMomentEncoding, second_payload.second_moment[parameter_name])
    assert second_encoding.moment_code.reshape(-1)[:256].tobytes() == (
        admissible_second.moment_code.reshape(-1)[:256].tobytes()
    )
    assert second_encoding.moment_scale[:1].tobytes() == (
        admissible_second.moment_scale[:1].tobytes()
    )
    assert second_encoding.moment_code.reshape(-1)[256:512].tobytes() != (
        admissible_second.moment_code.reshape(-1)[256:512].tobytes()
    )
    np.testing.assert_array_equal(
        second.parameter_registry["blocks.00000000.down_projection.weight"][:, :5],
        first.parameter_registry["blocks.00000000.down_projection.weight"][:, :5],
    )
    ages = second.optimizer_state.cohort_ages
    assert ages.update_count == _TWO_APPLIES
    for ordinal in map(int, selected_ordinals):
        assert ages.first_beta_product[ordinal] == np.float32(optimizer.beta_one)
        assert ages.second_beta_product[ordinal] == np.float32(optimizer.beta_two)


def test_should_refuse_noncanonical_freeze_container_types_when_decoding_selection() -> None:
    # Given: a list-backed selection and an object that is not the exact selection record
    wrong_ordinals = cast(tuple[str, ...], [])

    # When: either value crosses its owning validation boundary
    # Then: both refuse instead of accepting a mutable or duck-typed container
    with pytest.raises(CanonicalReferenceError, match="must be a tuple"):
        FreezeSelection(update_cohort_ordinals=wrong_ordinals)
    with pytest.raises(CanonicalReferenceError, match="exact FreezeSelection"):
        frozen_cohort_ordinals(plan_parameter_shapes(_graph()), cast(FreezeSelection, object()))


def test_should_advance_generation_and_count_when_every_cohort_is_frozen() -> None:
    # Given: a fresh AdamW32 transaction selecting every complete update cohort
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph, 0.25)
    gradients = _registry(graph, 0.5)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    selection = FreezeSelection(
        update_cohort_ordinals=tuple(
            str(ordinal) for ordinal in range(cohort_count(plan_parameter_shapes(graph)))
        )
    )

    # When: the all-frozen optimizer apply commits successfully
    result = _apply(graph, parameters, gradients, state, selection)
    before_payload = cast(AdamW32Payload, state.payload)
    after_payload = cast(AdamW32Payload, result.optimizer_state.payload)

    # Then: parameters, moments and products stay exact; generation and count advance
    for name in parameters:
        np.testing.assert_array_equal(result.parameter_registry[name], parameters[name])
        np.testing.assert_array_equal(
            after_payload.first_moment[name], before_payload.first_moment[name]
        )
        np.testing.assert_array_equal(
            after_payload.second_moment[name], before_payload.second_moment[name]
        )
    before_ages = state.cohort_ages
    after_ages = result.optimizer_state.cohort_ages
    np.testing.assert_array_equal(after_ages.first_beta_product, before_ages.first_beta_product)
    np.testing.assert_array_equal(after_ages.second_beta_product, before_ages.second_beta_product)
    assert result.optimizer_state.parameter_generation_id != state.parameter_generation_id
    assert after_ages.update_count == before_ages.update_count + 1


def test_should_refuse_a_duck_typed_optimizer_step_request_when_exact_type_is_required() -> None:
    # Given: valid configurations but an object outside the exact transaction record type
    graph = _graph()

    # When: optimizer dispatch validates the request before reading any of its fields
    # Then: it refuses the duck-typed object at the public transaction boundary
    with pytest.raises(CanonicalReferenceError, match="exact OptimizerStepRequest"):
        apply_step(
            graph_configuration=graph,
            optimizer_configuration=_optimizer(),
            request=cast(OptimizerStepRequest, object()),
        )


@pytest.mark.parametrize(
    ("block_number", "intermediate_index"),
    (
        pytest.param(True, 0, id="boolean-block"),
        pytest.param(0, False, id="boolean-intermediate"),
        pytest.param(0, 3, id="outside-intermediate"),
    ),
)
def test_should_refuse_intermediate_cohort_when_coordinate_is_not_admitted(
    block_number: object, intermediate_index: object
) -> None:
    # Given: a block-intermediate coordinate with one invalid component
    graph = _graph()

    # When: the coordinate is mapped to its complete update cohort
    # Then: boolean components and an out-of-graph intermediate index refuse
    with pytest.raises(CanonicalReferenceError):
        intermediate_update_cohort_ordinal(
            plan_parameter_shapes(graph),
            cast(int, block_number),
            cast(int, intermediate_index),
        )


def test_should_fail_closed_when_parameter_role_is_outside_cohort_registry() -> None:
    # Given: a foreign parameter role supplied to the exhaustive cohort dispatch
    foreign = ParameterSpec("foreign", (1,), "bias", cast(ParameterRole, "foreign"), None)

    # When: its element is mapped through the closed role registry
    # Then: the unreachable dispatch guard fails closed
    with pytest.raises(AssertionError, match="Expected code to be unreachable"):
        update_cohort_ordinal(optimizer_cohort_layout(plan_parameter_shapes(_graph())), foreign, 0)
