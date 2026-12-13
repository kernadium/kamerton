"""Strict binary32 AdamW parameter-update arithmetic for the optimizer facade."""

from dataclasses import dataclass
from typing import Protocol, final

import numpy as np

from ...configuration import OptimizerConfiguration
from ...configuration.optimizer import round_binary32_scalar
from ...data_type import DataTypeError, FloatTensor, require_finite
from ..cohorts import OptimizerCohortLayout, parameter_cohort_activity
from ..ports import OptimizerError, OptimizerParameterSpec
from .reference_update import _update_parameter as _reference_update_parameter

_ONE = 1.0


class _CohortAgeProducts(Protocol):
    @property
    def first_beta_product(self) -> FloatTensor: ...

    @property
    def second_beta_product(self) -> FloatTensor: ...


@final
@dataclass(frozen=True, slots=True)
class _ParameterUpdateContext:
    cohort_layout: OptimizerCohortLayout
    optimizer_configuration: OptimizerConfiguration
    cohort_ages: _CohortAgeProducts
    frozen_cohorts: frozenset[int]
    high_precision_between_stores: bool = False


def _round_binary32(value: float | int, *, role: str) -> float:
    return round_binary32_scalar(value, role=role, error_type=OptimizerError)


def _round_tensor(value: FloatTensor, *, role: str) -> FloatTensor:
    rounded = np.asarray(value, dtype=np.float32)
    try:
        require_finite(rounded, role)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error
    return rounded


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _update_parameter(
    *,
    context: _ParameterUpdateContext,
    spec: OptimizerParameterSpec,
    operands: tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor],
) -> tuple[FloatTensor, FloatTensor, FloatTensor]:
    if context.high_precision_between_stores:
        return _reference_update_parameter(context=context, spec=spec, operands=operands)
    parameter, gradient, old_first, old_second = operands
    optimizer = context.optimizer_configuration
    beta_one = np.float32(optimizer.beta_one)
    beta_two = np.float32(optimizer.beta_two)
    learning_rate = np.float32(optimizer.learning_rate)
    cohort_ordinal, active = parameter_cohort_activity(
        context.cohort_layout, spec, parameter, context.frozen_cohorts
    )
    next_parameter = parameter.copy()
    next_first = old_first.copy()
    next_second = old_second.copy()
    if not bool(active.any()):
        return next_parameter, next_first, next_second

    active_cohorts = cohort_ordinal[active]
    first_correction = _round_tensor(
        np.float32(_ONE) - context.cohort_ages.first_beta_product[active_cohorts],
        role="first bias correction",
    )
    second_correction = _round_tensor(
        np.float32(_ONE) - context.cohort_ages.second_beta_product[active_cohorts],
        role="second bias correction",
    )
    one_minus_beta_one = np.float32(
        _round_binary32(_ONE - optimizer.beta_one, role="one minus beta_one")
    )
    first_decay = _round_tensor(beta_one * old_first[active], role="first moment decay")
    first_innovation = _round_tensor(
        one_minus_beta_one * gradient[active], role="first moment innovation"
    )
    active_first = _round_tensor(first_decay + first_innovation, role="first moment")
    gradient_square = _round_tensor(gradient[active] * gradient[active], role="gradient square")
    one_minus_beta_two = np.float32(
        _round_binary32(_ONE - optimizer.beta_two, role="one minus beta_two")
    )
    second_decay = _round_tensor(beta_two * old_second[active], role="second moment decay")
    second_innovation = _round_tensor(
        one_minus_beta_two * gradient_square, role="second moment innovation"
    )
    active_second = _round_tensor(second_decay + second_innovation, role="second moment")
    corrected_first = _round_tensor(active_first / first_correction, role="corrected first")
    corrected_second = _round_tensor(active_second / second_correction, role="corrected second")
    root_second = _round_tensor(np.sqrt(corrected_second), role="second-moment root")
    denominator = _round_tensor(
        root_second + np.float32(optimizer.optimizer_epsilon),
        role="AdamW denominator",
    )
    adaptive_direction = _round_tensor(corrected_first / denominator, role="adaptive direction")
    decay_fraction = _round_binary32(
        optimizer.learning_rate * optimizer.weight_decay,
        role="decay fraction",
    )
    decay_multiplier = (
        _round_binary32(_ONE - decay_fraction, role="decay multiplier")
        if spec.graph_role != "output_projection_bias"
        else _ONE
    )
    decayed_parameter = _round_tensor(
        parameter[active] * np.float32(decay_multiplier), role="decayed parameter"
    )
    adaptive_delta = _round_tensor(learning_rate * adaptive_direction, role="adaptive delta")
    next_parameter[active] = _round_tensor(
        decayed_parameter - adaptive_delta, role="master parameter"
    )
    next_first[active] = active_first
    next_second[active] = active_second
    return (
        _round_tensor(next_parameter, role="master parameter"),
        _round_tensor(next_first, role="first moment"),
        _round_tensor(next_second, role="second moment"),
    )
