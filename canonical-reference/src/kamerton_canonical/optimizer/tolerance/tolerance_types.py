"""Typed generated TOL-001 optimizer-apply records."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, final

from ...data_type import Float64Tensor
from ...diagnostics.elementary_envelope import ElementaryRouteEnvelopeRequirement
from .q8_tolerance_records import Q8MomentReconstructionFloor

type ElementaryRoute = Literal["division", "sqrt"]
OptimizerRouteEnvelopeRequirement = ElementaryRouteEnvelopeRequirement


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerToleranceInputs:
    """Carry prior-state and gradient absolute floors into one optimizer apply."""

    master_parameter: Mapping[str, Float64Tensor]
    gradient: Mapping[str, Float64Tensor]
    first_moment: Mapping[str, Float64Tensor]
    second_moment: Mapping[str, Float64Tensor]
    first_beta_product: Float64Tensor
    second_beta_product: Float64Tensor


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerTensorTolerance:
    """Carry one optimizer output's concrete, pre-route-binding absolute floor."""

    comparison_id: str
    shape: tuple[int, ...]
    per_coordinate_absolute_limits: Float64Tensor
    concrete_absolute_floor: float
    q8_reconstruction: Q8MomentReconstructionFloor | None
    physical_reason_ids: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerApplyToleranceAsset:
    """Retain every generated numeric optimizer output floor for one canonical apply."""

    asset_version: str
    tolerance_decision_id: str
    master_parameters: tuple[OptimizerTensorTolerance, ...]
    first_moments: tuple[OptimizerTensorTolerance, ...]
    second_moments: tuple[OptimizerTensorTolerance, ...]
    first_beta_product: OptimizerTensorTolerance
    second_beta_product: OptimizerTensorTolerance
    exact_update_count: int
    route_envelope_requirements: tuple[OptimizerRouteEnvelopeRequirement, ...]
