"""Muon admission, diagnostic-count independence and complete-cohort isolation."""

from copy import replace

import numpy as np
import pytest

from kamerton_canonical.configuration import OptimizerVariant, plan_parameter_shapes
from kamerton_canonical.optimizer.cohorts import FreezeSelection, muon_cohort_ordinals
from kamerton_canonical.optimizer.muon.blocks import is_muon_parameter
from kamerton_canonical.optimizer.muon.codec import MuonMomentumEncoding, decode_muon_momentum
from kamerton_canonical.optimizer.muon.payload import MuonHybridPayload
from kamerton_canonical.optimizer.ports import OptimizerError, optimizer_parameter_specifications
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from tests.muon.reset_support import with_nonfixed_second_neuron
from tests.muon.support import apply_muon, muon_configuration, muon_request, state_bytes
from tests.optimizer_state.optimizer_state_codec_support import graph, parameters


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_ignore_diagnostic_count_when_numeric_state_and_parameters_are_equal(
    variant: OptimizerVariant,
) -> None:
    # Given: Identical live state and masters with only the uint64 diagnostic count changed.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    warm = apply_muon(model, optimizer, values, initial)
    other = replace(
        warm.optimizer_state,
        cohort_ages=replace(warm.optimizer_state.cohort_ages, update_count=123),
    )
    # When: Both ordinary transactions consume the same gradients and cohort products.
    normal = apply_muon(model, optimizer, warm.parameter_registry, warm.optimizer_state)
    advanced = apply_muon(model, optimizer, warm.parameter_registry, other)
    # Then: No numerical value or stored momentum depends on that diagnostic count.
    assert tuple(value.tobytes() for value in normal.parameter_registry.values()) == tuple(
        value.tobytes() for value in advanced.parameter_registry.values()
    )
    assert [
        (name, raw)
        for name, raw in state_bytes(model, normal.optimizer_state)
        if name != "optimizer_state.update_count"
    ] == [
        (name, raw)
        for name, raw in state_bytes(model, advanced.optimizer_state)
        if name != "optimizer_state.update_count"
    ]
    assert advanced.optimizer_state.cohort_ages.update_count == other.cohort_ages.update_count + 1


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("muon_hybrid32", id="fp32"),
        pytest.param("muon_hybrid_blockwise8bit", id="q8"),
    ],
)
def test_should_exclude_frozen_direction_before_norm_when_frozen_gradient_is_huge(
    variant: OptimizerVariant,
) -> None:
    # Given: One frozen intermediate neuron and an otherwise identical real warm state.
    model = graph("adamw32")
    plan = plan_parameter_shapes(model)
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    warm = apply_muon(model, optimizer, values, initial)
    frozen = FreezeSelection(update_cohort_ordinals=(str(min(muon_cohort_ordinals(plan))),))
    gradients = {name: np.full_like(value, 0.125) for name, value in values.items()}
    for specification in optimizer_parameter_specifications(plan):
        if is_muon_parameter(specification):
            selected = (
                (slice(None), 0)
                if specification.graph_role == "block_down_projection_weight"
                else (0, slice(None))
            )
            gradients[specification.name][selected] = np.finfo(np.float32).max
    # When: The frozen coordinates would overflow the norm if they were not zeroed beforehand.
    normal = apply_muon(
        model, optimizer, warm.parameter_registry, warm.optimizer_state, freeze=frozen
    )
    huge = apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        request=muon_request(
            warm.parameter_registry, warm.optimizer_state, freeze=frozen, gradients=gradients
        ),
    )
    # Then: The entire result is bit-identical, not merely the frozen output coordinates.
    assert tuple(value.tobytes() for value in normal.parameter_registry.values()) == tuple(
        value.tobytes() for value in huge.parameter_registry.values()
    )
    assert state_bytes(model, normal.optimizer_state) == state_bytes(model, huge.optimizer_state)


@pytest.mark.parametrize(
    "mutation",
    [
        pytest.param("incomplete", id="incomplete-exact-type"),
        pytest.param("extra-momentum", id="wrong-role-partition"),
        pytest.param("second-matrix", id="forbidden-second-moment"),
        pytest.param("wrong-storage", id="wrong-storage-type"),
    ],
)
def test_should_refuse_without_publication_when_muon_payload_partition_is_forged(
    mutation: str,
) -> None:
    # Given: An intact source state and one independently malformed tagged payload.
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid32")
    values = parameters(model)
    state = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    assert type(state.payload) is MuonHybridPayload
    before = state_bytes(model, state), tuple(value.tobytes() for value in values.values())
    if mutation == "incomplete":
        payload = object.__new__(MuonHybridPayload)
    else:
        momentum = dict(state.payload.muon_momentum)
        second = dict(state.payload.second_moment)
        name = next(iter(momentum))
        if mutation == "extra-momentum":
            remainder = next(iter(state.payload.first_moment))
            momentum[remainder] = state.payload.first_moment[remainder]
        elif mutation == "second-matrix":
            second[name] = np.zeros_like(values[name])
        else:
            momentum[name] = np.zeros(values[name].shape, dtype=np.float64)
        payload = replace(state.payload, muon_momentum=momentum, second_moment=second)
    # When: The actual transaction authenticates its complete tagged state.
    with pytest.raises(OptimizerError):
        apply_muon(model, optimizer, values, replace(state, payload=payload))
    # Then: Neither master bytes nor the original authenticated state have changed.
    assert (
        state_bytes(model, state),
        tuple(value.tobytes() for value in values.values()),
    ) == before


def test_should_use_unquantized_new_momentum_when_first_q8_step_is_applied() -> None:
    # Given: Both variants start at zero, with new momentum not exactly reconstructible by q8.
    model = graph("adamw32")
    values = parameters(model)
    gradients = {
        name: (np.arange(value.size, dtype=np.float32).reshape(value.shape) + np.float32(1.0))
        * np.float32(0.0625)
        for name, value in values.items()
    }
    results = []
    for variant in ("muon_hybrid32", "muon_hybrid_blockwise8bit"):
        optimizer = muon_configuration(variant)
        initial = create_state(
            graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
        )
        results.append(
            apply_step(
                graph_configuration=model,
                optimizer_configuration=optimizer,
                request=muon_request(values, initial, gradients=gradients),
            )
        )
    fp32, quantized = results
    # When: The newly formed momentum drives the step before its between-step encoding.
    assert type(fp32.optimizer_state.payload) is MuonHybridPayload
    assert type(quantized.optimizer_state.payload) is MuonHybridPayload
    mismatches = []
    for name, encoding in quantized.optimizer_state.payload.muon_momentum.items():
        assert type(encoding) is MuonMomentumEncoding
        full = fp32.optimizer_state.payload.muon_momentum[name]
        assert isinstance(full, np.ndarray)
        mismatches.append(decode_muon_momentum(encoding).tobytes() != full.tobytes())
    # Then: First-step masters agree exactly despite genuinely different next-step stored histories.
    assert any(mismatches)
    assert tuple(value.tobytes() for value in fp32.parameter_registry.values()) == tuple(
        value.tobytes() for value in quantized.parameter_registry.values()
    )


def test_should_preserve_a_nonfixed_peer_until_unfreeze_when_freezes_repeat() -> None:
    # Given: A valid tiny historical q8 peer that would move if decoded and re-encoded.
    model = graph("adamw32")
    optimizer = muon_configuration("muon_hybrid_blockwise8bit")
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    warm = with_nonfixed_second_neuron(apply_muon(model, optimizer, values, initial))
    assert type(warm.optimizer_state.payload) is MuonHybridPayload
    before = warm.optimizer_state.payload.muon_momentum
    cohort = min(muon_cohort_ordinals(plan_parameter_shapes(model))) + 1
    freeze = FreezeSelection(update_cohort_ordinals=(str(cohort),))
    current = warm
    # When: Other neurons update repeatedly, then the retained peer is explicitly unfrozen.
    for _apply_number in range(3):
        current = apply_muon(
            model, optimizer, current.parameter_registry, current.optimizer_state, freeze=freeze
        )
        assert type(current.optimizer_state.payload) is MuonHybridPayload
        for name, encoding in current.optimizer_state.payload.muon_momentum.items():
            old = before[name]
            assert type(encoding) is MuonMomentumEncoding and type(old) is MuonMomentumEncoding
            peer = (
                (slice(None), 1)
                if encoding.parameter_role == "block_down_projection_weight"
                else (1, slice(None))
            )
            assert encoding.moment_code[peer].tobytes() == old.moment_code[peer].tobytes()
            assert encoding.moment_scale[peer].tobytes() == old.moment_scale[peer].tobytes()
    resumed = apply_muon(model, optimizer, current.parameter_registry, current.optimizer_state)
    # Then: Freeze preserved exact bytes, while ordinary unfreeze resumes the next real update.
    assert type(resumed.optimizer_state.payload) is MuonHybridPayload
    for name, encoding in resumed.optimizer_state.payload.muon_momentum.items():
        old = before[name]
        assert type(encoding) is MuonMomentumEncoding and type(old) is MuonMomentumEncoding
        assert encoding.moment_code.tobytes() != old.moment_code.tobytes()
