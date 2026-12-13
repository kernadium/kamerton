"""Small actual transactions for role assignment, remainder reuse and atomic state."""

from copy import replace

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    OptimizerConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.cohorts import FreezeSelection, cohort_count, muon_cohort_ordinals
from kamerton_canonical.optimizer.muon.blocks import is_muon_parameter
from kamerton_canonical.optimizer.muon.codebook import MUON_ZERO_CODE
from kamerton_canonical.optimizer.muon.codec import MuonMomentumEncoding
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.ports import OptimizerError, optimizer_parameter_specifications
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from tests.muon.support import apply_muon, muon_configuration, muon_request, state_bytes
from tests.optimizer_state.optimizer_state_codec_support import graph, parameters


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_store_only_specified_roles_when_fresh_muon_state_is_created(
    variant: OptimizerVariant,
) -> None:
    # Given: A complete small graph with boundary matrices, block projections, gains and bias.
    model = graph("adamw32")
    values = parameters(model)
    optimizer = muon_configuration(variant)
    # When: The actual optimizer creates and authenticates its tagged storage.
    state = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    # Then: Only the three block matrix roles have momentum; the remainder has fp32 moment pairs.
    assert type(state.payload) is MuonHybridPayload
    specs = optimizer_parameter_specifications(plan_parameter_shapes(model))
    assert tuple(state.payload.muon_momentum) == tuple(
        spec.name for spec in specs if is_muon_parameter(spec)
    )
    assert tuple(state.payload.first_moment) == tuple(
        spec.name for spec in specs if not is_muon_parameter(spec)
    )
    assert tuple(state.payload.second_moment) == tuple(state.payload.first_moment)
    for momentum in state.payload.muon_momentum.values():
        if variant == "muon_hybrid32":
            assert isinstance(momentum, np.ndarray) and not momentum.view(np.uint32).any()
        else:
            assert type(momentum) is MuonMomentumEncoding
            assert (
                bool((momentum.moment_code == MUON_ZERO_CODE).all())
                and not momentum.moment_scale.view(np.uint32).any()
            )


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_reuse_exact_adamw_remainder_when_muon_matrices_update(
    variant: OptimizerVariant,
) -> None:
    # Given: Identical masters, gradients and shared hyperparameters in two ordinary variants.
    model = graph("adamw32")
    values = parameters(model)
    muon = muon_configuration(variant)
    adamw = OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=muon.learning_rate,
        beta_one=muon.beta_one,
        beta_two=muon.beta_two,
        optimizer_epsilon=muon.optimizer_epsilon,
        weight_decay=muon.weight_decay,
        variant_payload=muon.variant_payload,
    )
    muon_state = create_state(
        graph_configuration=model, optimizer_configuration=muon, parameter_registry=values
    )
    adamw_state = create_state(
        graph_configuration=model, optimizer_configuration=adamw, parameter_registry=values
    )
    # When: Both complete transactions use the existing AdamW leaf for remainder roles.
    observed = apply_muon(model, muon, values, muon_state)
    control = apply_muon(model, adamw, values, adamw_state)
    # Then: All remainder bytes match while Muon intermediate products stay exactly one.
    for spec in optimizer_parameter_specifications(plan_parameter_shapes(model)):
        if not is_muon_parameter(spec):
            assert (
                observed.parameter_registry[spec.name].tobytes()
                == control.parameter_registry[spec.name].tobytes()
            )
    ordinals = sorted(muon_cohort_ordinals(plan_parameter_shapes(model)))
    assert observed.optimizer_state.cohort_ages.first_beta_product[ordinals].tolist() == [
        1.0
    ] * len(ordinals)
    assert observed.optimizer_state.cohort_ages.second_beta_product[ordinals].tolist() == [
        1.0
    ] * len(ordinals)
    assert observed.optimizer_state.cohort_ages.update_count == 1


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_preserve_all_payload_bytes_when_every_cohort_is_frozen(
    variant: OptimizerVariant,
) -> None:
    # Given: A nonfresh state and a complete request-local freeze selection.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    warm = apply_muon(model, optimizer, values, initial)
    before = state_bytes(model, warm.optimizer_state)
    count = cohort_count(plan_parameter_shapes(model))
    frozen = FreezeSelection(update_cohort_ordinals=tuple(str(value) for value in range(count)))
    # When: Another real apply is admitted with all cohorts frozen.
    observed = apply_muon(
        model, optimizer, warm.parameter_registry, warm.optimizer_state, freeze=frozen
    )
    # Then: Only the diagnostic count changes among state payload records; masters remain exact.
    after = state_bytes(model, observed.optimizer_state)
    assert [
        (name, payload) for name, payload in before if name != "optimizer_state.update_count"
    ] == [(name, payload) for name, payload in after if name != "optimizer_state.update_count"]
    assert (
        observed.optimizer_state.cohort_ages.update_count
        == warm.optimizer_state.cohort_ages.update_count + 1
    )
    assert tuple(tensor.tobytes() for tensor in observed.parameter_registry.values()) == tuple(
        tensor.tobytes() for tensor in warm.parameter_registry.values()
    )


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param("missing-gradient", id="missing-gradient"),
        pytest.param("count-overflow", id="count-overflow"),
        pytest.param("wrong-muon-product", id="wrong-muon-product"),
        pytest.param("nonfinite-gradient", id="nonfinite-gradient"),
    ],
)
def test_should_leave_sources_unchanged_when_complete_muon_transaction_refuses(
    failure: str,
) -> None:
    # Given: Valid source bytes and one independently malformed transaction operand.
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid_blockwise8bit")
    values = parameters(model)
    state = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    original = tuple(tensor.tobytes() for tensor in values.values()), state_bytes(model, state)
    gradients = {name: np.full_like(tensor, 0.125) for name, tensor in values.items()}
    bad_state = state
    if failure == "missing-gradient":
        gradients.pop(next(iter(gradients)))
    elif failure == "count-overflow":
        bad_state = replace(
            state, cohort_ages=replace(state.cohort_ages, update_count=(1 << 64) - 1)
        )
    elif failure == "wrong-muon-product":
        products = state.cohort_ages.first_beta_product.copy()
        products[min(muon_cohort_ordinals(plan_parameter_shapes(model)))] = np.float32(0.5)
        bad_state = replace(
            state, cohort_ages=replace(state.cohort_ages, first_beta_product=products)
        )
    else:
        gradients[next(iter(gradients))].fill(np.nan)
    # When: The existing complete transaction authenticates before private computation/publication.
    with pytest.raises(OptimizerError):
        apply_step(
            graph_configuration=model,
            optimizer_configuration=optimizer,
            request=muon_request(values, bad_state, gradients=gradients),
        )
    # Then: Original caller master/state bytes remain exact on every refusal branch.
    assert (
        tuple(tensor.tobytes() for tensor in values.values()),
        state_bytes(model, state),
    ) == original
