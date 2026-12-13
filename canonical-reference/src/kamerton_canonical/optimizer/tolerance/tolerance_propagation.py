"""Per-parameter fp32 propagation for generated optimizer-apply tolerances."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final, final

import numpy as np

from ...configuration import OptimizerConfiguration
from ...data_type import Float64Tensor, FloatTensor
from ...diagnostics.elementary_envelope import (
    ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
    derive_elementary_ulp_coefficient,
)
from ...errors import CanonicalReferenceError
from ..cohorts import OptimizerCohortLayout, parameter_cohort_activity
from ..ports import OptimizerParameterSpec
from .tolerance_arithmetic import (
    divide_with_floor,
    floor_norm,
    fp32_quantums,
    immutable_floor,
    scale_with_floor,
    sqrt_with_floor,
    square_with_floor,
    sum_with_floor,
)
from .tolerance_types import (
    ElementaryRoute,
    OptimizerRouteEnvelopeRequirement,
    OptimizerToleranceInputs,
)

_ROUTE_REQUIREMENT: Final = "engine_admitted_finite_ulp_envelope"


@dataclass(frozen=True, slots=True)
class _RouteValues:
    spec: OptimizerParameterSpec
    corrected_first: FloatTensor
    corrected_second: FloatTensor
    root_second: FloatTensor
    denominator: FloatTensor
    adaptive_direction: FloatTensor
    learning_rate: np.float32


@dataclass(frozen=True, slots=True)
class _ParameterDerivation:
    master_parameter: FloatTensor
    master_parameter_floor: Float64Tensor
    first_moment: FloatTensor
    first_moment_floor: Float64Tensor
    second_moment: FloatTensor
    second_moment_floor: Float64Tensor
    route_requirements: tuple[OptimizerRouteEnvelopeRequirement, ...]


@dataclass(frozen=True, slots=True)
class _ActiveValues:
    spec: OptimizerParameterSpec
    parameter: FloatTensor
    gradient: FloatTensor
    old_first: FloatTensor
    old_second: FloatTensor
    ordinals: np.ndarray[tuple[int, ...], np.dtype[np.int64]]
    mask: np.ndarray[tuple[int, ...], np.dtype[np.bool_]]


@dataclass(frozen=True, slots=True)
class _Corrections:
    first: FloatTensor
    first_floor: Float64Tensor
    second: FloatTensor
    second_floor: Float64Tensor


@dataclass(frozen=True, slots=True)
class _MomentValues:
    first: FloatTensor
    first_floor: Float64Tensor
    second: FloatTensor
    second_floor: Float64Tensor


@dataclass(frozen=True, slots=True)
class _AdaptiveValues:
    corrected_first: FloatTensor
    corrected_second: FloatTensor
    root_second: FloatTensor
    denominator: FloatTensor
    direction: FloatTensor
    direction_floor: Float64Tensor


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerTolerancePropagator:
    """Bind one apply's shared propagation inputs before deriving each parameter."""

    cohort_layout: OptimizerCohortLayout
    optimizer: OptimizerConfiguration
    parameter_registry: Mapping[str, FloatTensor]
    gradient_registry: Mapping[str, FloatTensor]
    inputs: OptimizerToleranceInputs
    first_product: FloatTensor
    first_product_floor: Float64Tensor
    second_product: FloatTensor
    second_product_floor: Float64Tensor
    frozen: frozenset[int]

    def derive(
        self,
        spec: OptimizerParameterSpec,
        old_first: FloatTensor,
        old_second: FloatTensor,
    ) -> _ParameterDerivation:
        """Propagate one registry parameter through the canonical AdamW apply."""

        parameter = self.parameter_registry[spec.name]
        gradient = self.gradient_registry[spec.name]
        ordinals, active = parameter_cohort_activity(
            self.cohort_layout, spec, parameter, self.frozen
        )
        values = _ActiveValues(spec, parameter, gradient, old_first, old_second, ordinals, active)
        if not bool(active.any()):
            return _inactive_derivation(self, values)
        active_parameter = parameter[active]
        active_ordinals = ordinals[active]
        zero_floor = immutable_floor(np.zeros(active_parameter.shape, dtype=np.float64))
        corrections = _bias_corrections(self, active_parameter.shape, active_ordinals, zero_floor)
        moments = _updated_moments(self, values)
        adaptive = _adaptive_values(self, active_parameter.shape, corrections, moments, zero_floor)
        next_master, next_master_floor = _updated_master(self, values, adaptive)
        learning_rate = np.float32(self.optimizer.learning_rate)
        return _ParameterDerivation(
            _scatter(parameter, active, next_master),
            _scatter_floor(self.inputs.master_parameter[spec.name], active, next_master_floor),
            _scatter(old_first, active, moments.first),
            _scatter_floor(self.inputs.first_moment[spec.name], active, moments.first_floor),
            _scatter(old_second, active, moments.second),
            _scatter_floor(self.inputs.second_moment[spec.name], active, moments.second_floor),
            _route_rows(
                _RouteValues(
                    spec,
                    adaptive.corrected_first,
                    adaptive.corrected_second,
                    adaptive.root_second,
                    adaptive.denominator,
                    adaptive.direction,
                    learning_rate,
                )
            ),
        )


def _inactive_derivation(
    propagator: OptimizerTolerancePropagator, values: _ActiveValues
) -> _ParameterDerivation:
    name = values.spec.name
    return _ParameterDerivation(
        values.parameter,
        propagator.inputs.master_parameter[name],
        values.old_first,
        propagator.inputs.first_moment[name],
        values.old_second,
        propagator.inputs.second_moment[name],
        (),
    )


def _bias_corrections(
    propagator: OptimizerTolerancePropagator,
    shape: tuple[int, ...],
    ordinals: np.ndarray[tuple[int, ...], np.dtype[np.int64]],
    zero_floor: Float64Tensor,
) -> _Corrections:
    ones = np.ones(shape, dtype=np.float32)
    first, first_floor = sum_with_floor(
        ones,
        zero_floor,
        propagator.first_product[ordinals],
        propagator.first_product_floor[ordinals],
        subtract=True,
    )
    second, second_floor = sum_with_floor(
        ones,
        zero_floor,
        propagator.second_product[ordinals],
        propagator.second_product_floor[ordinals],
        subtract=True,
    )
    return _Corrections(first, first_floor, second, second_floor)


def _updated_moments(
    propagator: OptimizerTolerancePropagator, values: _ActiveValues
) -> _MomentValues:
    active = values.mask
    name = values.spec.name
    active_gradient = values.gradient[active]
    first_decay, first_decay_floor = scale_with_floor(
        values.old_first[active],
        propagator.inputs.first_moment[name][active],
        np.float32(propagator.optimizer.beta_one),
    )
    first_innovation, first_innovation_floor = scale_with_floor(
        active_gradient,
        propagator.inputs.gradient[name][active],
        np.float32(1.0 - propagator.optimizer.beta_one),
    )
    first, first_floor = sum_with_floor(
        first_decay, first_decay_floor, first_innovation, first_innovation_floor
    )
    gradient_square, gradient_square_floor = square_with_floor(
        active_gradient, propagator.inputs.gradient[name][active]
    )
    second_decay, second_decay_floor = scale_with_floor(
        values.old_second[active],
        propagator.inputs.second_moment[name][active],
        np.float32(propagator.optimizer.beta_two),
    )
    second_innovation, second_innovation_floor = scale_with_floor(
        gradient_square,
        gradient_square_floor,
        np.float32(1.0 - propagator.optimizer.beta_two),
    )
    second, second_floor = sum_with_floor(
        second_decay, second_decay_floor, second_innovation, second_innovation_floor
    )
    return _MomentValues(first, first_floor, second, second_floor)


def _adaptive_values(
    propagator: OptimizerTolerancePropagator,
    shape: tuple[int, ...],
    corrections: _Corrections,
    moments: _MomentValues,
    zero_floor: Float64Tensor,
) -> _AdaptiveValues:
    corrected_first, corrected_first_floor = divide_with_floor(
        moments.first, moments.first_floor, corrections.first, corrections.first_floor
    )
    corrected_second, corrected_second_floor = divide_with_floor(
        moments.second, moments.second_floor, corrections.second, corrections.second_floor
    )
    root_second, root_second_floor = sqrt_with_floor(corrected_second, corrected_second_floor)
    epsilon = np.float32(propagator.optimizer.optimizer_epsilon)
    denominator, denominator_floor = sum_with_floor(
        root_second,
        root_second_floor,
        np.full(shape, epsilon, dtype=np.float32),
        zero_floor,
    )
    direction, direction_floor = divide_with_floor(
        corrected_first,
        corrected_first_floor,
        denominator,
        denominator_floor,
        candidate_denominator_lower_bound=epsilon,
    )
    return _AdaptiveValues(
        corrected_first,
        corrected_second,
        root_second,
        denominator,
        direction,
        direction_floor,
    )


def _updated_master(
    propagator: OptimizerTolerancePropagator,
    values: _ActiveValues,
    adaptive: _AdaptiveValues,
) -> tuple[FloatTensor, Float64Tensor]:
    learning_rate = np.float32(propagator.optimizer.learning_rate)
    adaptive_delta, adaptive_delta_floor = scale_with_floor(
        adaptive.direction, adaptive.direction_floor, learning_rate
    )
    decay_fraction = np.float32(
        propagator.optimizer.learning_rate * propagator.optimizer.weight_decay
    )
    decay_multiplier = (
        np.float32(1.0 - decay_fraction)
        if values.spec.graph_role != "output_projection_bias"
        else np.float32(1.0)
    )
    decayed, decayed_floor = scale_with_floor(
        values.parameter[values.mask],
        propagator.inputs.master_parameter[values.spec.name][values.mask],
        decay_multiplier,
    )
    return sum_with_floor(
        decayed, decayed_floor, adaptive_delta, adaptive_delta_floor, subtract=True
    )


def _scatter(
    prior: FloatTensor,
    active: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    update: FloatTensor,
) -> FloatTensor:
    result = prior.copy()
    result[active] = update
    return np.asarray(result, dtype=np.float32)


def _scatter_floor(
    prior: Float64Tensor,
    active: np.ndarray[tuple[int, ...], np.dtype[np.bool_]],
    update: Float64Tensor,
) -> Float64Tensor:
    result = np.array(prior, dtype=np.float64, copy=True)
    result[active] = update
    return immutable_floor(result)


def _route_rows(values: _RouteValues) -> tuple[OptimizerRouteEnvelopeRequirement, ...]:
    target = f"{values.spec.name}.master_parameter"
    denominator_f64 = values.denominator.astype(np.float64)
    first_f64 = np.abs(values.corrected_first.astype(np.float64))
    root_f64 = values.root_second.astype(np.float64)
    root_coefficient = float(np.max(float(values.learning_rate) * first_f64 / denominator_f64**2))
    second_coefficients = np.zeros(root_f64.shape, dtype=np.float64)
    nonzero_root = root_f64 > 0.0
    if bool(((~nonzero_root) & (first_f64 != 0.0)).any()):
        raise CanonicalReferenceError("nonzero corrected first moment has zero second-moment root")
    second_coefficients[nonzero_root] = (
        float(values.learning_rate)
        * first_f64[nonzero_root]
        / (2.0 * root_f64[nonzero_root] * denominator_f64[nonzero_root] ** 2)
    )
    rows: tuple[tuple[str, ElementaryRoute, FloatTensor, float], ...] = (
        (
            "corrected_first.divide",
            "division",
            values.corrected_first,
            float(np.max(float(values.learning_rate) / denominator_f64)),
        ),
        (
            "corrected_second.divide",
            "division",
            values.corrected_second,
            float(np.max(second_coefficients)),
        ),
        ("root_second.sqrt", "sqrt", values.root_second, root_coefficient),
        (
            "adaptive_direction.divide",
            "division",
            values.adaptive_direction,
            float(values.learning_rate),
        ),
    )
    route_requirements: list[OptimizerRouteEnvelopeRequirement] = []
    for suffix, family, value, coefficient in rows:
        quantum = floor_norm(fp32_quantums(value))
        route_requirements.append(
            OptimizerRouteEnvelopeRequirement(
                requirement_id=f"optimizer:{values.spec.name}:{suffix}:{_ROUTE_REQUIREMENT}",
                route_id=f"{values.spec.name}.{suffix}",
                function_family=family,
                target_comparison_id=target,
                ulp_coefficients=(
                    derive_elementary_ulp_coefficient("binary32", quantum, coefficient),
                ),
                catalog_series_id=ELEMENTARY_ENVELOPE_CATALOG_SERIES_ID,
                physical_reason_id="elementary_function_route_envelope",
                base_floor_overlap_reason_id="fp32_optimizer_operation_rounding",
            )
        )
    return tuple(route_requirements)
