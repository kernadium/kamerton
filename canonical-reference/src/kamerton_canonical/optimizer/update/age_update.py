"""Advance cohort products and form the private context for one admitted apply."""

from __future__ import annotations

from copy import replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from ...configuration import OptimizerConfiguration
from ...configuration.optimizer import _is_muon_variant
from ...data_type import FloatTensor
from ..cohorts import muon_cohort_ordinals, optimizer_cohort_layout
from ..ports import OptimizerParameterPlan
from ..state_persistence.storage import readonly_tensor
from .reference_update import _advance_product as _reference_advance_product
from .update import _ParameterUpdateContext, _round_tensor

if TYPE_CHECKING:
    from .core import UpdateCohortAgeState


def _advance_product(
    product: FloatTensor, beta: float, name: str, frozen_cohorts: frozenset[int]
) -> FloatTensor:
    advanced = product.copy()
    active = np.ones(product.shape, dtype=np.bool_)
    if frozen_cohorts:
        active[np.fromiter(frozen_cohorts, dtype=np.int64, count=len(frozen_cohorts))] = False
    advanced[active] = _round_tensor(np.multiply(product[active], np.float32(beta)), role=name)
    return readonly_tensor(_round_tensor(advanced, role=name))


def prepare_update_context(
    parameter_plan: OptimizerParameterPlan,
    optimizer_configuration: OptimizerConfiguration,
    cohort_ages: UpdateCohortAgeState,
    frozen_cohorts: frozenset[int],
    high_precision: bool,
) -> tuple[UpdateCohortAgeState, _ParameterUpdateContext]:
    """Preserve ordinary product stores, selecting the reference only when explicit."""
    advance = (
        partial(_reference_advance_product, high_precision=True)
        if high_precision
        else _advance_product
    )
    frozen_products = frozen_cohorts
    if _is_muon_variant(optimizer_configuration.optimizer_variant):
        frozen_products = frozen_products | muon_cohort_ordinals(parameter_plan)
    next_ages = replace(
        cohort_ages,
        first_beta_product=advance(
            cohort_ages.first_beta_product,
            optimizer_configuration.beta_one,
            "first_beta_product",
            frozen_products,
        ),
        second_beta_product=advance(
            cohort_ages.second_beta_product,
            optimizer_configuration.beta_two,
            "second_beta_product",
            frozen_products,
        ),
        update_count=cohort_ages.update_count + 1,
    )
    return next_ages, _ParameterUpdateContext(
        optimizer_cohort_layout(parameter_plan),
        optimizer_configuration,
        next_ages,
        frozen_cohorts,
        high_precision,
    )
