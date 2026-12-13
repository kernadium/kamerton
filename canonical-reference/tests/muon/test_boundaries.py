"""Exact resource accounting, compatibility order and unqualified-route refusals."""

import hashlib
from copy import replace

import numpy as np
import pytest

from kamerton_canonical.configuration import (
    OptimizerVariant,
    first_optimizer_state_compatibility_difference,
    plan_parameter_shapes,
)
from kamerton_canonical.optimizer.muon.blocks import is_muon_parameter
from kamerton_canonical.optimizer.ports import OptimizerError, optimizer_parameter_specifications
from kamerton_canonical.optimizer.state_persistence.state_codec import dump_state, load_state
from kamerton_canonical.optimizer.state_persistence.state_records import optimizer_state_records
from kamerton_canonical.optimizer.state_persistence.state_resource_budget import (
    optimizer_state_resource_budget,
)
from kamerton_canonical.optimizer.tolerance.tolerance import (
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from kamerton_canonical.runner.optimizer_composition.optimizer_registry_adapter import (
    canonical_optimizer_parameter_registry_port,
)
from kamerton_canonical.tensorpack import encode_tensorpack
from tests.muon.support import apply_muon, muon_configuration, muon_request, state_bytes
from tests.optimizer_state.optimizer_state_codec_support import (
    bindings,
    candidate,
    graph,
    parameters,
)
from tests.optimizer_state.optimizer_state_codec_support import optimizer as adamw_configuration


@pytest.mark.parametrize(
    "variant",
    [pytest.param("muon_hybrid32", id="fp32"), pytest.param("muon_hybrid_blockwise8bit", id="q8")],
)
@pytest.mark.parametrize(
    "blocks", [pytest.param(1, id="one-block"), pytest.param(65, id="repeated-blocks")]
)
def test_should_attain_exact_resource_budget_when_complete_state_is_encoded(
    variant: OptimizerVariant, blocks: int
) -> None:
    # Given: Real fresh state with either a single block or repeated lexical block names.
    model = graph("adamw32", block_count=blocks, output_bias=False)
    plan = plan_parameter_shapes(model)
    configuration = muon_configuration(variant)
    state = create_state(
        graph_configuration=model,
        optimizer_configuration=configuration,
        parameter_registry=parameters(model),
    )
    records = optimizer_state_records(plan, state)
    # When: Generic canonical TensorPack encoding and the independent closed-form budget run.
    raw = encode_tensorpack(records)
    budget = optimizer_state_resource_budget(plan, variant)
    # Then: Physical bytes, record count and native payload extents attain all derived bounds.
    assert budget.maximum_file_byte_count == len(raw)
    assert budget.maximum_tensor_count == len(records)
    assert budget.maximum_total_payload_byte_count == sum(len(record.payload) for record in records)


def test_should_compare_beta_before_momentum_when_both_compatibility_fields_differ() -> None:
    # Given: Valid independent thirteen-field records differing at both beta_two and momentum.
    model = graph("adamw32")
    current = bindings(
        model, muon_configuration("muon_hybrid32"), parameters(model)
    ).optimizer_state_compatibility
    changed = replace(current, beta_two=0.5, momentum=0.25)
    # When: The protected comparison sequence chooses the first incompatible meaning.
    difference = first_optimizer_state_compatibility_difference(current, changed)
    # Then: Beta precedes momentum; equal records have no difference.
    assert difference == "beta_two"
    assert first_optimizer_state_compatibility_difference(current, current) is None


@pytest.mark.parametrize(
    "source",
    [
        pytest.param("adamw32", id="old-adamw"),
        pytest.param("muon_hybrid32", id="other-muon-storage"),
    ],
)
def test_should_refuse_implicit_conversion_when_target_uses_muon_q8(
    source: OptimizerVariant,
) -> None:
    # Given: An AdamW or Muon-FP32 state, not an alias of Muon q8.
    model = graph("adamw32")
    values = parameters(model)
    configuration = (
        adamw_configuration(source) if source == "adamw32" else muon_configuration(source)
    )
    original = candidate(model, configuration, values)
    payloads = dump_state(bindings=bindings(model, configuration, values), candidate=original)
    # When: The exact ordinary loader independently derives the q8 target compatibility.
    with pytest.raises(ValueError, match="incompatible"):
        load_state(
            bindings=bindings(model, muon_configuration("muon_hybrid_blockwise8bit"), values),
            payloads=payloads,
            descriptor_byte_count=len(payloads.descriptor_bytes),
            descriptor_sha256=hashlib.sha256(payloads.descriptor_bytes).hexdigest(),
        )
    # Then: Refusal has not converted or mutated the source state.
    assert (
        dump_state(bindings=bindings(model, configuration, values), candidate=original) == payloads
    )


@pytest.mark.parametrize(
    "variant",
    [pytest.param("muon_hybrid32", id="fp32"), pytest.param("muon_hybrid_blockwise8bit", id="q8")],
)
def test_should_decay_active_zero_direction_when_no_numeric_age_exists(
    variant: OptimizerVariant,
) -> None:
    # Given: Active finite masters and exactly-zero initial history and gradients.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    gradients = {name: np.zeros_like(value) for name, value in values.items()}
    # When: The true-zero NS branch still permits ordinary unadjusted-rate matrix decay.
    result = apply_step(
        graph_configuration=model,
        optimizer_configuration=optimizer,
        request=muon_request(values, initial, gradients=gradients),
    )
    # Then: Every Muon master has exact decay-only bytes, not a skipped update or NaN.
    multiplier = np.float32(1.0) - np.float32(
        np.float32(optimizer.learning_rate) * np.float32(optimizer.weight_decay)
    )
    for specification in optimizer_parameter_specifications(plan_parameter_shapes(model)):
        if is_muon_parameter(specification):
            expected = values[specification.name] * multiplier
            assert result.parameter_registry[specification.name].tobytes() == expected.tobytes()


@pytest.mark.parametrize(
    "variant",
    [pytest.param("muon_hybrid32", id="fp32"), pytest.param("muon_hybrid_blockwise8bit", id="q8")],
)
def test_should_refuse_skipped_stores_without_mutating_source_when_unspecified(
    variant: OptimizerVariant,
) -> None:
    # Given: A valid current Muon request and no specified skipped-store diagnostic profile.
    model = graph("adamw32")
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    before = state_bytes(model, initial)
    # When: A caller explicitly asks to bypass the prescribed FP32 working stores.
    with pytest.raises(OptimizerError, match="skipped-store"):
        apply_step(
            graph_configuration=model,
            optimizer_configuration=optimizer,
            request=muon_request(values, initial),
            high_precision_between_stores=True,
        )
    # Then: No diagnostic profile is invented and source state remains unchanged.
    assert state_bytes(model, initial) == before


@pytest.mark.parametrize(
    "variant",
    [pytest.param("muon_hybrid32", id="fp32"), pytest.param("muon_hybrid_blockwise8bit", id="q8")],
)
def test_should_refuse_borrowed_adamw_tolerance_when_muon_has_no_qualified_asset(
    variant: OptimizerVariant,
) -> None:
    # Given: Real Muon state and the old AdamW-only analytic tolerance entrypoint.
    model = graph("adamw32")
    plan = plan_parameter_shapes(model)
    optimizer = muon_configuration(variant)
    values = parameters(model)
    initial = create_state(
        graph_configuration=model, optimizer_configuration=optimizer, parameter_registry=values
    )
    before = state_bytes(model, initial)
    # When: The ordinary tolerance producer is asked to derive an unsupported Muon asset.
    with pytest.raises(ValueError, match="own independently derived qualification"):
        derive_optimizer_apply_tolerance_asset(
            plan,
            optimizer,
            muon_request(values, initial),
            zero_optimizer_tolerance_inputs(plan),
            parameter_registry_port=canonical_optimizer_parameter_registry_port(),
        )
    # Then: No tolerance or golden is fabricated, and the actual optimizer remains usable.
    assert state_bytes(model, initial) == before
    assert (
        apply_muon(model, optimizer, values, initial).optimizer_state.cohort_ages.update_count == 1
    )
