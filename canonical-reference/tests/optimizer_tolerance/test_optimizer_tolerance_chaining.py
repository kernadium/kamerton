"""Regression coverage for chained Hybrid-q8 optimizer tolerance floors."""

import math
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.codec import is_q8_eligible
from kamerton_canonical.optimizer.tolerance.tolerance import (
    OptimizerApplyToleranceAsset,
    OptimizerTensorTolerance,
)
from kamerton_canonical.optimizer.update.core import OptimizerStepRequest
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
    derive_optimizer_apply_tolerance_asset,
    zero_optimizer_tolerance_inputs,
)
from kamerton_canonical.runner.suite.suite_tolerance_generation import _next_optimizer_inputs

type Registry = dict[str, NDArray[np.float32]]

_ELIGIBLE_WEIGHT = "input_projection.weight"


def _graph() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=64,
        model_width=64,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


def _optimizer() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="hybrid_blockwise_adamw8bit",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _registry(graph: ModelConfiguration) -> Registry:
    return {spec.name: np.zeros(spec.shape, dtype=np.float32) for spec in parameter_specs(graph)}


def _row(
    rows: tuple[OptimizerTensorTolerance, ...], comparison_id: str
) -> OptimizerTensorTolerance:
    return next(row for row in rows if row.comparison_id == comparison_id)


def _assert_finite(asset: OptimizerApplyToleranceAsset) -> None:
    rows = (
        *asset.master_parameters,
        *asset.first_moments,
        *asset.second_moments,
        asset.first_beta_product,
        asset.second_beta_product,
    )
    assert all(
        math.isfinite(row.concrete_absolute_floor)
        and bool(np.isfinite(row.per_coordinate_absolute_limits).all())
        for row in rows
    )


def test_should_preserve_the_full_codec_floor_when_two_hybrid_q8_applies_run() -> None:
    # Given: a threshold-eligible hybrid-q8 matrix and its first optimizer request
    graph = _graph()
    optimizer = _optimizer()
    parameters = _registry(graph)
    gradients = _registry(graph)
    eligible_spec = next(spec for spec in parameter_specs(graph) if spec.name == _ELIGIBLE_WEIGHT)
    assert eligible_spec.shape == (64, 64)
    assert is_q8_eligible(eligible_spec)
    gradients[_ELIGIBLE_WEIGHT][0, 0] = np.float32(1.0)
    state = create_state(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        parameter_registry=parameters,
    )
    first_request = OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=MappingProxyType(parameters),
        gradient_registry=GradientRegistry(
            entries=MappingProxyType(gradients),
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )

    # When: the first tolerance is chained bitwise into a second apply derivation
    exact_zero = zero_optimizer_tolerance_inputs(graph)
    first_asset = derive_optimizer_apply_tolerance_asset(
        graph, optimizer, first_request, exact_zero
    )
    first_result = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=first_request,
    )

    comparison_id = f"{_ELIGIBLE_WEIGHT}.second_moment"
    second_row = _row(first_asset.second_moments, comparison_id)
    q8_floor = second_row.q8_reconstruction
    assert q8_floor is not None
    combined = second_row.per_coordinate_absolute_limits
    codec = q8_floor.per_coordinate_absolute_limits
    chained = _next_optimizer_inputs(first_asset, exact_zero.gradient)
    observed = chained.second_moment[_ELIGIBLE_WEIGHT]
    second_request = OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=first_result.parameter_registry,
        gradient_registry=GradientRegistry(
            entries=MappingProxyType(gradients),
            source_parameter_generation_id=first_result.optimizer_state.parameter_generation_id,
        ),
        optimizer_state=first_result.optimizer_state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )
    second_asset = derive_optimizer_apply_tolerance_asset(graph, optimizer, second_request, chained)

    # Then: the codec component is retained exactly and the second tolerance stays finite
    assert bool((combined >= codec).all())
    assert bool((combined > codec).any())
    assert np.array_equal(observed.view(np.uint64), combined.view(np.uint64))
    _assert_finite(second_asset)
