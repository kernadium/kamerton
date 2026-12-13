"""Generated graph-phase TOL-001 floors and symbolic elementary-route requirements."""

from dataclasses import dataclass
from typing import Final, final

import numpy as np

from ...configuration import ModelConfiguration, WorkloadConfiguration
from ...data_type import Float64Tensor, NumericMode, immutable_float64_tensor, require_numeric_mode
from ...data_type.bfloat16 import bfloat16_bits_from_float64, float64_from_bfloat16_bits
from ...diagnostics.norm2 import upper_bound_norm2, upper_bound_product
from ...diagnostics.tolerance import (
    Bfloat16DiscreteGate,
    ReductionTolerance,
    compose_absolute_limit,
    derive_bfloat16_discrete_gate,
    derive_reduction_tolerance,
)
from ...diagnostics.tolerance_asset_records import (
    ComparisonToleranceAsset,
    DependencyToleranceRow,
    GraphPhaseToleranceAsset,
    IntrinsicReductionFloor,
    StoreFloor,
    StoreMode,
)
from ...diagnostics.tolerance_trace import TolerancePhase, validate_graph_numeric_trace
from ...errors import CanonicalReferenceError
from ...kernels.numeric_trace import (
    AnalyticDependencyTrace,
    NumericTrace,
    ReductionTrace,
    StoreTrace,
)
from .graph_tolerance_routes import GenerationRouteContribution, derive_graph_route_rows

_STORE_REASON_ID: Final = "declared_store_result_quantum"
_BF16_SIGN: Final = 0x8000
_BF16_MAXIMUM: Final = 0xFFFF
_BF16_INFINITY: Final = 0x7F80


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class _ComparisonPropagation:
    dependencies: tuple[DependencyToleranceRow, ...]
    intrinsic_reductions: tuple[IntrinsicReductionFloor, ...]
    generation_routes: tuple[GenerationRouteContribution, ...]


def _fp32_quantums(stored: np.ndarray[tuple[int, ...], np.dtype[np.float32]]) -> Float64Tensor:
    with np.errstate(over="ignore"):
        upward = np.nextafter(stored, np.float32(np.inf), dtype=np.float32)
        downward = np.nextafter(stored, np.float32(-np.inf), dtype=np.float32)
    stored_f64 = stored.astype(np.float64)
    up_distance = np.where(np.isfinite(upward), upward.astype(np.float64) - stored_f64, 0.0)
    down_distance = np.where(np.isfinite(downward), stored_f64 - downward.astype(np.float64), 0.0)
    return immutable_float64_tensor(np.maximum(up_distance, down_distance))


def _bf16_neighbors(bits: int) -> tuple[int, ...]:
    if bits in {0x0000, _BF16_SIGN}:
        return (0x0001, 0x8001)
    candidates = (bits - 1, bits + 1)
    return tuple(
        candidate
        for candidate in candidates
        if 0 <= candidate <= _BF16_MAXIMUM and candidate & _BF16_INFINITY != _BF16_INFINITY
    )


def _bf16_quantums(pre_round: Float64Tensor) -> Float64Tensor:
    quantums: list[float] = []
    for value in pre_round.reshape(-1):
        bits = bfloat16_bits_from_float64(float(value))
        stored = float64_from_bfloat16_bits(bits)
        neighbors = _bf16_neighbors(bits)
        if not neighbors:
            raise CanonicalReferenceError("bf16 store has no finite adjacent result quantum")
        quantums.append(
            max(abs(float64_from_bfloat16_bits(neighbor) - stored) for neighbor in neighbors)
        )
    return immutable_float64_tensor(np.asarray(quantums, dtype=np.float64).reshape(pre_round.shape))


def _store_floor(trace: StoreTrace) -> StoreFloor:
    quantums = (
        _fp32_quantums(trace.stored)
        if trace.numeric_mode == "fp32"
        else _bf16_quantums(trace.pre_round)
    )
    norm = upper_bound_norm2(quantums, "store result quantum")
    return StoreFloor(
        store_site=trace.site,
        numeric_mode=trace.numeric_mode,
        per_coordinate_absolute_quantums=quantums,
        absolute_quantum_norm=norm,
        physical_reason_id=_STORE_REASON_ID,
    )


def _directed_add_coordinates(left: Float64Tensor, right: Float64Tensor) -> Float64Tensor:
    result = left + right
    result = np.where(
        (left == 0.0) & (right == 0.0),
        0.0,
        np.nextafter(result, np.inf),
    )
    if not bool(np.isfinite(result).all()):
        raise CanonicalReferenceError("coordinate equation bound must remain finite")
    return immutable_float64_tensor(result)


def _local_reduction(
    store: StoreTrace,
    reductions: dict[str, ReductionTolerance],
) -> ReductionTolerance:
    local = reductions.get(store.site)
    if local is not None:
        return local
    return derive_reduction_tolerance(
        ReductionTrace(
            store.site,
            "one_term_elementwise_store",
            store.pre_round,
            immutable_float64_tensor(np.abs(store.pre_round)),
            1,
        )
    )


def _comparison_propagation(
    store_site: str,
    reductions: dict[str, ReductionTolerance],
    dependency_traces: tuple[AnalyticDependencyTrace, ...],
    generation_routes: tuple[GenerationRouteContribution, ...],
    resolved: dict[str, ComparisonToleranceAsset],
) -> _ComparisonPropagation:
    local_generation_routes = tuple(
        row for row in generation_routes if row.target_comparison_id == store_site
    )
    dependency_rows: list[DependencyToleranceRow] = []
    intrinsic_rows: list[IntrinsicReductionFloor] = []
    for raw in dependency_traces:
        source_id = raw.source_comparison_id
        target_id = raw.target_comparison_id
        if target_id != store_site:
            continue
        factor = float(raw.amplification_factor)
        if source_id in resolved:
            source_floor = resolved[source_id].concrete_absolute_floor
            propagated = upper_bound_product(
                source_floor,
                factor,
                "dependency propagated floor",
            )
            dependency_rows.append(
                DependencyToleranceRow(
                    source_comparison_id=source_id,
                    source_absolute_floor=source_floor,
                    amplification_factor=factor,
                    propagated_absolute_floor=propagated,
                    physical_reason_id=raw.physical_reason_id,
                )
            )
            continue
        if source_id in reductions and source_id != store_site:
            reduction = reductions[source_id]
            propagated = upper_bound_product(
                reduction.absolute_near_zero_guard,
                factor,
                "intrinsic reduction propagated floor",
            )
            intrinsic_rows.append(
                IntrinsicReductionFloor(
                    reduction_site=source_id,
                    reduction_tolerance=reduction,
                    amplification_factor=factor,
                    propagated_absolute_floor=propagated,
                    physical_reason_id="intrinsic_reduction_propagation",
                )
            )
    return _ComparisonPropagation(
        dependencies=tuple(dependency_rows),
        intrinsic_reductions=tuple(intrinsic_rows),
        generation_routes=local_generation_routes,
    )


def _composed_absolute_floor(
    local: ReductionTolerance,
    store_floor: StoreFloor,
    propagation: _ComparisonPropagation,
) -> float:
    return compose_absolute_limit(
        local.absolute_near_zero_guard,
        absolute_floors=(
            (store_floor.physical_reason_id, store_floor.absolute_quantum_norm),
            *(
                (row.physical_reason_id, row.propagated_absolute_floor)
                for row in propagation.intrinsic_reductions
            ),
            *(
                (row.physical_reason_id, row.propagated_absolute_floor)
                for row in propagation.generation_routes
            ),
        ),
        dependencies=tuple(
            (
                row.source_comparison_id,
                row.source_absolute_floor,
                row.amplification_factor,
            )
            for row in propagation.dependencies
        ),
    ).absolute_limit


def _constant_coordinate_floor(shape: tuple[int, ...], value: float) -> Float64Tensor:
    return immutable_float64_tensor(np.full(shape, value, dtype=np.float64))


def _coordinate_floors(
    store: StoreTrace,
    local: ReductionTolerance,
    store_floor: StoreFloor,
    propagation: _ComparisonPropagation,
) -> Float64Tensor:
    coordinate_floors = _directed_add_coordinates(
        local.per_coordinate_absolute_limits,
        store_floor.per_coordinate_absolute_quantums,
    )
    propagated_values = (
        *(row.propagated_absolute_floor for row in propagation.dependencies),
        *(row.propagated_absolute_floor for row in propagation.intrinsic_reductions),
        *(row.propagated_absolute_floor for row in propagation.generation_routes),
    )
    for propagated_value in propagated_values:
        coordinate_floors = _directed_add_coordinates(
            coordinate_floors,
            _constant_coordinate_floor(store.pre_round.shape, propagated_value),
        )
    return coordinate_floors


def _discrete_gate(
    store: StoreTrace,
    local: ReductionTolerance,
    store_floor: StoreFloor,
    coordinate_floors: Float64Tensor,
) -> tuple[Bfloat16DiscreteGate | None, tuple[int, ...]]:
    gate = None
    exemptions: tuple[int, ...] = ()
    if store.numeric_mode == "bf16":
        gate = derive_bfloat16_discrete_gate(
            tensor_kappa2=local.tensor_kappa2,
            exact_zero_reduction=local.exact_zero_reduction,
            reduction_extent=local.reduction_extent,
            element_count=store.pre_round.size,
        )
        threshold = 2.0 * store_floor.per_coordinate_absolute_quantums
        exemptions = tuple(
            int(index) for index in np.flatnonzero((coordinate_floors > threshold).reshape(-1))
        )
    return gate, exemptions


def _physical_reasons(
    local: ReductionTolerance,
    store_floor: StoreFloor,
    propagation: _ComparisonPropagation,
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            (
                *local.physical_reason_ids,
                store_floor.physical_reason_id,
                *(row.physical_reason_id for row in propagation.intrinsic_reductions),
                *(row.physical_reason_id for row in propagation.dependencies),
                *(row.physical_reason_id for row in propagation.generation_routes),
            )
        )
    )


def _comparison_asset(
    store: StoreTrace,
    reductions: dict[str, ReductionTolerance],
    dependency_traces: tuple[AnalyticDependencyTrace, ...],
    generation_routes: tuple[GenerationRouteContribution, ...],
    resolved: dict[str, ComparisonToleranceAsset],
) -> ComparisonToleranceAsset:
    local = _local_reduction(store, reductions)
    store_floor = _store_floor(store)
    propagation = _comparison_propagation(
        store.site,
        reductions,
        dependency_traces,
        generation_routes,
        resolved,
    )
    coordinate_floors = _coordinate_floors(store, local, store_floor, propagation)
    concrete_absolute_floor = max(
        _composed_absolute_floor(local, store_floor, propagation),
        upper_bound_norm2(coordinate_floors, "comparison coordinate floor"),
    )
    gate, exemptions = _discrete_gate(store, local, store_floor, coordinate_floors)
    return ComparisonToleranceAsset(
        comparison_id=store.site,
        shape=store.pre_round.shape,
        numeric_mode=store.numeric_mode,
        local_reduction=local,
        store_floor=store_floor,
        intrinsic_reduction_floors=propagation.intrinsic_reductions,
        dependencies=propagation.dependencies,
        relative_accumulation_limit=local.relative_accumulation_limit,
        concrete_absolute_floor=concrete_absolute_floor,
        per_coordinate_concrete_absolute_floors=coordinate_floors,
        bfloat16_discrete_gate=gate,
        cancellation_exempt_flat_indices=exemptions,
        physical_reason_ids=_physical_reasons(local, store_floor, propagation),
    )


def derive_graph_phase_tolerance_asset(
    configuration: ModelConfiguration,
    workload_configuration: WorkloadConfiguration,
    phase: TolerancePhase,
    numeric_mode: NumericMode,
    trace: NumericTrace,
) -> GraphPhaseToleranceAsset:
    """Validate one complete graph trace and derive its engine-independent phase asset."""

    checked_mode = require_numeric_mode(numeric_mode)
    validate_graph_numeric_trace(
        configuration,
        workload_configuration,
        phase,
        checked_mode,
        trace,
    )
    reductions = {item.site: derive_reduction_tolerance(item) for item in trace.reductions}
    elementary = {item.site: item for item in trace.elementary_functions}
    generation_routes, route_requirements = derive_graph_route_rows(
        phase,
        elementary,
        trace.analytic_dependencies,
    )
    resolved: dict[str, ComparisonToleranceAsset] = {}
    comparisons: list[ComparisonToleranceAsset] = []
    for store in trace.stores:
        comparison = _comparison_asset(
            store,
            reductions,
            trace.analytic_dependencies,
            generation_routes,
            resolved,
        )
        resolved[store.site] = comparison
        comparisons.append(comparison)
    return GraphPhaseToleranceAsset(
        asset_version="tol001_graph_phase_asset_v1",
        tolerance_decision_id="TOL-001",
        phase=phase,
        numeric_mode=checked_mode,
        comparisons=tuple(comparisons),
        generation_route_contributions=generation_routes,
        route_envelope_requirements=route_requirements,
    )


__all__ = [
    "ComparisonToleranceAsset",
    "DependencyToleranceRow",
    "GraphPhaseToleranceAsset",
    "IntrinsicReductionFloor",
    "StoreFloor",
    "StoreMode",
    "derive_graph_phase_tolerance_asset",
]
