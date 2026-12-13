"""Canonical judge asset records; no generator, graph, or elementary witness imports."""

from dataclasses import dataclass
from typing import Final, Literal, final

from ..data_type import Float64Tensor, NumericMode
from .elementary_envelope import ElementaryRouteEnvelopeRequirement
from .tolerance_checks import Bfloat16DiscreteGate, ReductionTolerance

type TolerancePhase = Literal["canonical_backward_v1", "canonical_forward_v1"]
STRICT_GRAPH_MATH_IDENTITY: Final = "mpmath_1_3_0_dual_256_512_binary64_rne_v1"


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GenerationRouteContribution:
    """Retain one per-occurrence canonical libm error bound and propagated contribution."""

    contribution_id: str
    route_id: str
    function_family: str
    target_comparison_id: str
    witness_implementation_identity: str
    evaluation_dtype: str
    shape: tuple[int, ...]
    correctly_rounded_result: Float64Tensor
    observed_absolute_error: Float64Tensor
    correct_rounding_half_ulp: Float64Tensor
    absolute_error_bound_norm: float
    propagation_coefficient: float
    propagated_absolute_floor: float
    physical_reason_id: str


type StoreMode = Literal["bf16", "fp32"]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class StoreFloor:
    """Carry exact local result quantums for one declared graph store."""

    store_site: str
    numeric_mode: StoreMode
    per_coordinate_absolute_quantums: Float64Tensor
    absolute_quantum_norm: float
    physical_reason_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class DependencyToleranceRow:
    """Carry one resolved graph dependency and its concrete propagated floor."""

    source_comparison_id: str
    source_absolute_floor: float
    amplification_factor: float
    propagated_absolute_floor: float
    physical_reason_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class IntrinsicReductionFloor:
    """Carry one non-store reduction's concrete guard into its downstream comparison."""

    reduction_site: str
    reduction_tolerance: ReductionTolerance
    amplification_factor: float
    propagated_absolute_floor: float
    physical_reason_id: str


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ComparisonToleranceAsset:
    """Carry one store comparison's concrete floor and unresolved symbolic route inputs."""

    comparison_id: str
    shape: tuple[int, ...]
    numeric_mode: StoreMode
    local_reduction: ReductionTolerance
    store_floor: StoreFloor
    intrinsic_reduction_floors: tuple[IntrinsicReductionFloor, ...]
    dependencies: tuple[DependencyToleranceRow, ...]
    relative_accumulation_limit: float | None
    concrete_absolute_floor: float
    per_coordinate_concrete_absolute_floors: Float64Tensor
    bfloat16_discrete_gate: Bfloat16DiscreteGate | None
    cancellation_exempt_flat_indices: tuple[int, ...]
    physical_reason_ids: tuple[str, ...]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GraphPhaseToleranceAsset:
    """Carry a complete immutable forward or backward generated tolerance phase."""

    asset_version: str
    tolerance_decision_id: str
    phase: TolerancePhase
    numeric_mode: NumericMode
    comparisons: tuple[ComparisonToleranceAsset, ...]
    generation_route_contributions: tuple[GenerationRouteContribution, ...]
    route_envelope_requirements: tuple[ElementaryRouteEnvelopeRequirement, ...]
