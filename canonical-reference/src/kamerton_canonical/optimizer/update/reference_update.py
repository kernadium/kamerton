"""Diagnostic high-precision optimizer evaluation at the existing binary32 stores."""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
from numpy.typing import NDArray

from ...configuration.optimizer import round_binary32_scalar
from ...data_type import DataTypeError, FloatTensor, require_finite
from ..cohorts import parameter_cohort_activity
from ..ports import OptimizerError, OptimizerParameterSpec
from ..state_persistence.storage import readonly_tensor

if TYPE_CHECKING:
    from .update import _ParameterUpdateContext

_ONE = 1.0
type _ArithmeticTensor = NDArray[np.float32 | np.float64]


def _round_binary32(value: float | int, *, role: str, high_precision: bool = False) -> float:
    if not high_precision:
        return round_binary32_scalar(value, role=role, error_type=OptimizerError)
    try:
        rounded = float(value)
    except (OverflowError, TypeError, ValueError) as error:
        raise OptimizerError(f"{role} does not fit finite binary32") from error
    if not math.isfinite(rounded):
        raise OptimizerError(f"{role} must be finite binary32")
    return rounded


@overload
def _round_tensor(
    value: _ArithmeticTensor, *, role: str, high_precision: Literal[False] = False
) -> FloatTensor: ...


@overload
def _round_tensor(
    value: _ArithmeticTensor, *, role: str, high_precision: bool
) -> _ArithmeticTensor: ...


def _round_tensor(
    value: _ArithmeticTensor, *, role: str, high_precision: bool = False
) -> _ArithmeticTensor:
    rounded = np.asarray(value, dtype=np.float64 if high_precision else np.float32)
    try:
        require_finite(rounded, role)
    except DataTypeError as error:
        raise OptimizerError(str(error)) from error
    return cast(_ArithmeticTensor, rounded)


def _working_tensor(value: FloatTensor, high_precision: bool) -> _ArithmeticTensor:
    return cast(
        _ArithmeticTensor, value.astype(np.float64 if high_precision else np.float32, copy=False)
    )


def _advance_product(
    product: FloatTensor,
    beta: float,
    name: str,
    frozen_cohorts: frozenset[int],
    *,
    high_precision: bool = False,
) -> FloatTensor:
    advanced = product.copy()
    active = np.ones(product.shape, dtype=np.bool_)
    if frozen_cohorts:
        active[np.fromiter(frozen_cohorts, dtype=np.int64, count=len(frozen_cohorts))] = False
    arithmetic_dtype = np.float64 if high_precision else np.float32
    advanced[active] = _round_tensor(
        _working_tensor(product[active], high_precision) * arithmetic_dtype(beta),
        role=name,
    )
    return readonly_tensor(_round_tensor(advanced, role=name))


def _updated_moments(
    context: _ParameterUpdateContext,
    operands: tuple[_ArithmeticTensor, _ArithmeticTensor, _ArithmeticTensor],
) -> tuple[_ArithmeticTensor, _ArithmeticTensor]:
    """Keep ordered canonical primitives, or skip only their intermediate R32 stores."""
    gradient, old_first, old_second = operands
    optimizer = context.optimizer_configuration
    high_precision = context.high_precision_between_stores
    arithmetic_dtype = np.float64 if high_precision else np.float32
    round_intermediate = partial(_round_tensor, high_precision=high_precision)
    round_scalar = partial(_round_binary32, high_precision=high_precision)
    one_minus_beta_one = arithmetic_dtype(
        round_scalar(_ONE - optimizer.beta_one, role="one minus beta_one")
    )
    first_decay = round_intermediate(
        arithmetic_dtype(optimizer.beta_one) * old_first, role="first moment decay"
    )
    first_innovation = round_intermediate(
        one_minus_beta_one * gradient, role="first moment innovation"
    )
    gradient_square = round_intermediate(gradient * gradient, role="gradient square")
    one_minus_beta_two = arithmetic_dtype(
        round_scalar(_ONE - optimizer.beta_two, role="one minus beta_two")
    )
    second_decay = round_intermediate(
        arithmetic_dtype(optimizer.beta_two) * old_second, role="second moment decay"
    )
    second_innovation = round_intermediate(
        one_minus_beta_two * gradient_square, role="second moment innovation"
    )
    # Both logical FP32 moment stores precede same-step adaptation.
    return (
        _working_tensor(
            _round_tensor(first_decay + first_innovation, role="first moment"), high_precision
        ),
        _working_tensor(
            _round_tensor(second_decay + second_innovation, role="second moment"), high_precision
        ),
    )


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def _update_parameter(
    *,
    context: _ParameterUpdateContext,
    spec: OptimizerParameterSpec,
    operands: tuple[FloatTensor, FloatTensor, FloatTensor, FloatTensor],
) -> tuple[FloatTensor, FloatTensor, FloatTensor]:
    high_precision = context.high_precision_between_stores
    if not high_precision:
        raise OptimizerError("diagnostic optimizer requires explicit high-precision evaluation")
    arithmetic_dtype = np.float64 if high_precision else np.float32
    parameter, gradient, old_first, old_second = (
        _working_tensor(value, high_precision) for value in operands
    )
    round_intermediate = partial(_round_tensor, high_precision=high_precision)
    round_scalar = partial(_round_binary32, high_precision=high_precision)
    optimizer = context.optimizer_configuration
    learning_rate = arithmetic_dtype(optimizer.learning_rate)
    cohort_ordinal, active = parameter_cohort_activity(
        context.cohort_layout, spec, operands[0], context.frozen_cohorts
    )
    next_parameter, next_first, next_second = (
        value.copy() for value in (operands[0], operands[2], operands[3])
    )
    if not bool(active.any()):
        return next_parameter, next_first, next_second

    active_cohorts = cohort_ordinal[active]
    first_correction = round_intermediate(
        arithmetic_dtype(_ONE)
        - _working_tensor(context.cohort_ages.first_beta_product[active_cohorts], high_precision),
        role="first bias correction",
    )
    second_correction = round_intermediate(
        arithmetic_dtype(_ONE)
        - _working_tensor(context.cohort_ages.second_beta_product[active_cohorts], high_precision),
        role="second bias correction",
    )
    active_first, active_second = _updated_moments(
        context, (gradient[active], old_first[active], old_second[active])
    )
    corrected_first = round_intermediate(active_first / first_correction, role="corrected first")
    corrected_second = round_intermediate(
        active_second / second_correction, role="corrected second"
    )
    root_second = round_intermediate(np.sqrt(corrected_second), role="second-moment root")
    denominator = round_intermediate(
        root_second + arithmetic_dtype(optimizer.optimizer_epsilon),
        role="AdamW denominator",
    )
    adaptive_direction = round_intermediate(
        corrected_first / denominator, role="adaptive direction"
    )
    decay_fraction = round_scalar(
        optimizer.learning_rate * optimizer.weight_decay,
        role="decay fraction",
    )
    decay_multiplier = (
        round_scalar(_ONE - decay_fraction, role="decay multiplier")
        if spec.graph_role != "output_projection_bias"
        else _ONE
    )
    decayed_parameter = round_intermediate(
        parameter[active] * arithmetic_dtype(decay_multiplier), role="decayed parameter"
    )
    adaptive_delta = round_intermediate(learning_rate * adaptive_direction, role="adaptive delta")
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
