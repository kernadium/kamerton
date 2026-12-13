# source-exception: rules=SOURCE_MODULE_SIZE; reason=cohesive optimizer judge; owner=reference
"""Cross-artifact TOL-001 comparison for one optimizer apply."""
# Whole-asset refusal ordering and partial diagnostics share this single orchestration.

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NotRequired, TypedDict, Unpack, cast

import numpy as np

from ...configuration import OptimizerConfiguration
from ...configuration.optimizer import _is_muon_variant
from ...data_type import FloatTensor, immutable_float64_tensor
from ...diagnostics.elementary_envelope import ElementaryEnvelopeCatalog
from ...diagnostics.tolerance_calibration import (
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
    calibrated_tensor_diagnostic,
    resolve_calibrated_comparisons,
)
from ...diagnostics.tolerance_comparison import (
    ComparisonNoEvidence,
    NumericComparisonDiagnostic,
    ToleranceComparisonResult,
    ToleranceComparisonVerdict,
    gross_error_diagnostic,
    numeric_comparison_diagnostic,
)
from ...diagnostics.tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
    resolve_effective_absolute_bounds,
)
from ...errors import CanonicalReferenceError
from ..ports import (
    OptimizerParameterPlan,
    OptimizerParameterRegistryPort,
    OptimizerParameterSpec,
    _bounded_ordered_mapping_names,
    authenticate_optimizer_parameter_registry,
    optimizer_parameter_specifications,
)
from ..state_persistence.codec import BlockwiseMomentEncoding, is_q8_eligible
from ..state_persistence.storage import HybridBlockwiseAdamW8bitPayload
from ..update.core import OptimizerStepResult, _authenticate_optimizer_state
from .q8_tolerance import Q8MomentReconstructionFloor, derive_q8_reconstruction_floor
from .tolerance_asset_codec import (
    encode_optimizer_tolerance_asset,
    optimizer_tolerance_asset_sha256,
)
from .tolerance_asset_validation import validate_optimizer_tolerance_asset
from .tolerance_comparison_records import _AssetRows, _ComparisonState
from .tolerance_types import OptimizerApplyToleranceAsset

type OptimizerRoleDiagnostic = NumericComparisonDiagnostic | ComparisonNoEvidence | NoEvidence


@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerApplyRoleComparison:
    """Independent diagnostics never substitute for the authoritative whole-asset result."""

    comparisons: tuple[tuple[str, OptimizerRoleDiagnostic], ...]
    whole_asset_result: ToleranceComparisonResult
    exact_failure_reason_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RoleResolution:
    calibrated: Mapping[str, CalibratedRoleTolerance | NoEvidence | None]
    bounds: Mapping[str, float | NoEvidence]
    refusal: NoEvidence | None
    flushes_subnormals: bool = False


class OptimizerApplyComparisonArguments(TypedDict):
    parameter_plan: OptimizerParameterPlan
    optimizer: OptimizerConfiguration
    golden: OptimizerStepResult
    candidate: OptimizerStepResult
    asset: OptimizerApplyToleranceAsset
    route_bindings: tuple[ElementaryRouteBinding, ...]
    envelope_catalog: ElementaryEnvelopeCatalog
    parameter_registry_port: OptimizerParameterRegistryPort
    calibrated_scope: NotRequired[CalibratedToleranceScope | None]


def _no_evidence(reason_id: str, details: tuple[str, ...]) -> ComparisonNoEvidence:
    return ComparisonNoEvidence(status="no_evidence", reason_id=reason_id, detail_ids=details)


def _parameter_base(comparison_id: str, suffix: str) -> str:
    if not comparison_id.endswith(suffix) or comparison_id == suffix:
        raise CanonicalReferenceError("optimizer comparison ID has the wrong role suffix")
    return comparison_id[: -len(suffix)]


def _asset_rows(
    specifications: Sequence[OptimizerParameterSpec], asset: OptimizerApplyToleranceAsset
) -> _AssetRows:
    expected_names = tuple(spec.name for spec in specifications)
    observed_groups = (
        tuple(
            _parameter_base(row.comparison_id, ".master_parameter")
            for row in asset.master_parameters
        ),
        tuple(_parameter_base(row.comparison_id, ".first_moment") for row in asset.first_moments),
        tuple(_parameter_base(row.comparison_id, ".second_moment") for row in asset.second_moments),
    )
    if any(group != expected_names for group in observed_groups):
        raise CanonicalReferenceError("optimizer tolerance rows do not match the graph registry")
    return tuple(
        zip(
            specifications,
            asset.master_parameters,
            asset.first_moments,
            asset.second_moments,
            strict=True,
        )
    )


def _float64_bits(value: float) -> int:
    return int(np.asarray(value, dtype=np.float64).view(np.uint64).item())


def _same_float64_tensor(left: np.ndarray, right: np.ndarray) -> bool:
    return left.shape == right.shape and np.array_equal(
        np.ascontiguousarray(left).view(np.uint64),
        np.ascontiguousarray(right).view(np.uint64),
    )


def _same_q8_floor(
    observed: Q8MomentReconstructionFloor,
    expected: Q8MomentReconstructionFloor,
) -> bool:
    if (
        observed.kind != expected.kind
        or observed.shape != expected.shape
        or observed.code_distance_is_diagnostic_only != expected.code_distance_is_diagnostic_only
        or observed.scale_distance_is_diagnostic_only != expected.scale_distance_is_diagnostic_only
        or observed.physical_reason_id != expected.physical_reason_id
        or _float64_bits(observed.absolute_limit) != _float64_bits(expected.absolute_limit)
        or not _same_float64_tensor(
            observed.per_coordinate_absolute_limits,
            expected.per_coordinate_absolute_limits,
        )
        or len(observed.blocks) != len(expected.blocks)
    ):
        return False
    for left, right in zip(observed.blocks, expected.blocks, strict=True):
        if (
            left.block_number != right.block_number
            or left.start_flat_index != right.start_flat_index
            or left.stop_flat_index != right.stop_flat_index
            or left.golden_scale_bits != right.golden_scale_bits
            or left.reachable_scale_bits != right.reachable_scale_bits
            or left.physical_reason_id != right.physical_reason_id
            or _float64_bits(left.absolute_limit) != _float64_bits(right.absolute_limit)
            or not _same_float64_tensor(
                left.per_coordinate_absolute_limits,
                right.per_coordinate_absolute_limits,
            )
        ):
            return False
    return True


def _stored_q8(
    payload: HybridBlockwiseAdamW8bitPayload,
    spec: OptimizerParameterSpec,
    *,
    second: bool,
) -> BlockwiseMomentEncoding:
    stored = (payload.second_moment if second else payload.first_moment)[spec.name]
    if type(stored) is not BlockwiseMomentEncoding:
        raise CanonicalReferenceError("eligible golden optimizer moment lacks q8 storage")
    return stored


def _validate_q8_binding(
    *,
    optimizer: OptimizerConfiguration,
    golden: OptimizerStepResult,
    rows: _AssetRows,
) -> None:
    hybrid = optimizer.optimizer_variant == "hybrid_blockwise_adamw8bit"
    payload = golden.optimizer_state.payload
    if hybrid and type(payload) is not HybridBlockwiseAdamW8bitPayload:
        raise CanonicalReferenceError(
            "golden optimizer payload does not match its hybrid configuration"
        )
    for spec, _master, first, second in rows:
        expected_q8 = hybrid and is_q8_eligible(spec)
        if (first.q8_reconstruction is not None) != expected_q8 or (
            second.q8_reconstruction is not None
        ) != expected_q8:
            raise CanonicalReferenceError(
                "optimizer tolerance q8 presence violates OPT-STATE eligibility"
            )
        if not expected_q8:
            continue
        hybrid_payload = cast(HybridBlockwiseAdamW8bitPayload, payload)
        for row, stored, is_second in (
            (first, _stored_q8(hybrid_payload, spec, second=False), False),
            (second, _stored_q8(hybrid_payload, spec, second=True), True),
        ):
            observed = row.q8_reconstruction
            assert observed is not None
            expected = derive_q8_reconstruction_floor(stored)
            if not _same_q8_floor(observed, expected):
                role = "second" if is_second else "first"
                raise CanonicalReferenceError(
                    f"{spec.name} {role}-moment q8 floor is not derived from the golden encoding"
                )


def _base_floors(asset: OptimizerApplyToleranceAsset) -> dict[str, float]:
    rows = (
        *asset.master_parameters,
        *asset.first_moments,
        *asset.second_moments,
        asset.first_beta_product,
        asset.second_beta_product,
    )
    return {row.comparison_id: row.concrete_absolute_floor for row in rows}


def _candidate_registry_closure(value: object, expected_names: tuple[str, ...]) -> tuple[str, ...]:
    if not isinstance(value, Mapping):
        return ("candidate:not_a_parameter_registry",)
    registry = cast(Mapping[object, object], value)
    observed = _bounded_ordered_mapping_names(registry, len(expected_names))
    expected = frozenset(expected_names)
    observed_set = frozenset(observed)
    return (
        *(f"candidate:missing:{name}" for name in expected_names if name not in observed_set),
        *(
            f"candidate:extra:{name}"
            for name in observed
            if type(name) is str and name not in expected
        ),
        *(
            ("candidate:non_string_parameter_id",)
            if any(type(name) is not str for name in observed)
            else ()
        ),
    )


def _comparison_state(
    arguments: OptimizerApplyComparisonArguments,
) -> _ComparisonState | ComparisonNoEvidence:
    parameter_plan = arguments["parameter_plan"]
    optimizer = arguments["optimizer"]
    golden = arguments["golden"]
    candidate = arguments["candidate"]
    asset = arguments["asset"]
    if type(optimizer) is not OptimizerConfiguration:
        raise CanonicalReferenceError("optimizer comparison needs an exact configuration")
    if _is_muon_variant(optimizer.optimizer_variant):
        raise CanonicalReferenceError("Muon cannot borrow an AdamW qualification asset")
    if type(golden) is not OptimizerStepResult or type(candidate) is not OptimizerStepResult:
        raise CanonicalReferenceError("optimizer comparison needs exact step results")
    validate_optimizer_tolerance_asset(asset)
    parameter_registry_port = arguments["parameter_registry_port"]
    rows = _asset_rows(
        optimizer_parameter_specifications(parameter_plan),
        asset,
    )
    expected_names = tuple(spec.name for spec, _master, _first, _second in rows)
    if (
        not isinstance(golden.parameter_registry, Mapping)
        or _bounded_ordered_mapping_names(golden.parameter_registry, len(expected_names))
        != expected_names
    ):
        raise CanonicalReferenceError(
            "authenticated golden parameter registry is incomplete or unordered"
        )
    candidate_details = _candidate_registry_closure(candidate.parameter_registry, expected_names)
    if candidate_details:
        return _no_evidence("comparison_role_closure", candidate_details)
    golden_parameters, golden_generation, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=golden.parameter_registry,
        registry_port=parameter_registry_port,
    )
    candidate_parameters, candidate_generation, _ = authenticate_optimizer_parameter_registry(
        parameter_plan=parameter_plan,
        registry=candidate.parameter_registry,
        registry_port=parameter_registry_port,
    )
    golden_state = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer,
        parameter_generation_id=golden_generation,
        optimizer_state=golden.optimizer_state,
    )
    candidate_state = _authenticate_optimizer_state(
        parameter_plan=parameter_plan,
        optimizer_configuration=optimizer,
        parameter_generation_id=candidate_generation,
        optimizer_state=candidate.optimizer_state,
    )
    if asset.exact_update_count != golden_state.cohort_ages.update_count:
        raise CanonicalReferenceError(
            "optimizer tolerance update_count disagrees with its golden state"
        )
    _validate_q8_binding(optimizer=optimizer, golden=golden, rows=rows)
    return _ComparisonState(
        rows,
        golden_parameters,
        candidate_parameters,
        golden_state.first_moment,
        golden_state.second_moment,
        candidate_state.first_moment,
        candidate_state.second_moment,
        golden_state.cohort_ages,
        candidate_state.cohort_ages,
    )


def _resolved_diagnostic(
    comparison_id: str, golden: FloatTensor, candidate: FloatTensor, resolution: _RoleResolution
) -> OptimizerRoleDiagnostic:
    golden_f64 = immutable_float64_tensor(golden.astype(np.float64))
    candidate_f64 = immutable_float64_tensor(candidate.astype(np.float64))
    role = resolution.calibrated[comparison_id]
    if type(role) is NoEvidence:
        return (
            gross_error_diagnostic(
                comparison_id,
                golden_f64,
                candidate_f64,
                flushes_subnormals=resolution.flushes_subnormals,
            )
            or role
        )
    if role is not None:
        result = calibrated_tensor_diagnostic(role, (golden_f64, None), candidate_f64)
        return (
            _no_evidence(result.reason_id, result.unresolved_requirement_ids)
            if type(result) is NoEvidence
            else result
        )
    bound = resolution.bounds[comparison_id]
    if type(bound) is NoEvidence:
        return (
            gross_error_diagnostic(
                comparison_id,
                golden_f64,
                candidate_f64,
                flushes_subnormals=resolution.flushes_subnormals,
            )
            or bound
        )
    return numeric_comparison_diagnostic(
        comparison_id=comparison_id,
        golden=golden_f64,
        candidate=candidate_f64,
        absolute_limit=bound,
        relative_accumulation_limit=None,
        flushes_subnormals=resolution.flushes_subnormals,
    )


def _parameter_diagnostics(
    state: _ComparisonState, resolution: _RoleResolution
) -> list[tuple[str, OptimizerRoleDiagnostic]]:
    diagnostics: list[tuple[str, OptimizerRoleDiagnostic]] = []
    for spec, master, first, second in state.rows:
        for row, golden, candidate in (
            (master, state.golden_parameters[spec.name], state.candidate_parameters[spec.name]),
            (first, state.golden_first[spec.name], state.candidate_first[spec.name]),
            (second, state.golden_second[spec.name], state.candidate_second[spec.name]),
        ):
            diagnostics.append(
                (
                    row.comparison_id,
                    _resolved_diagnostic(
                        row.comparison_id,
                        golden,
                        candidate,
                        resolution,
                    ),
                )
            )
    return diagnostics


def _product_diagnostics(
    asset: OptimizerApplyToleranceAsset,
    state: _ComparisonState,
    resolution: _RoleResolution,
) -> list[tuple[str, OptimizerRoleDiagnostic]]:
    rows = (
        (
            asset.first_beta_product,
            state.golden_ages.first_beta_product,
            state.candidate_ages.first_beta_product,
        ),
        (
            asset.second_beta_product,
            state.golden_ages.second_beta_product,
            state.candidate_ages.second_beta_product,
        ),
    )
    return [
        (
            row.comparison_id,
            _resolved_diagnostic(
                row.comparison_id,
                golden_product,
                candidate_product,
                resolution,
            ),
        )
        for row, golden_product, candidate_product in rows
    ]


def _resolve_roles(arguments: OptimizerApplyComparisonArguments) -> _RoleResolution:
    asset = arguments["asset"]
    comparison_roles = (
        *(("masters", row.comparison_id) for row in asset.master_parameters),
        *(("moments", row.comparison_id) for row in (*asset.first_moments, *asset.second_moments)),
        ("cohort", asset.first_beta_product.comparison_id),
        ("cohort", asset.second_beta_product.comparison_id),
    )
    digest = optimizer_tolerance_asset_sha256(encode_optimizer_tolerance_asset(asset))
    calibrated: Mapping[str, CalibratedRoleTolerance | NoEvidence | None] | NoEvidence
    calibrated = resolve_calibrated_comparisons(
        arguments.get("calibrated_scope"),
        comparison_roles,
        digest,
    )
    refusal = calibrated if type(calibrated) is NoEvidence else None
    if type(calibrated) is NoEvidence:
        calibrated = {
            name: _calibrated_role(arguments, family, name, digest)
            for family, name in comparison_roles
        }
    resolution = (
        None
        if all(value is not None for value in calibrated.values())
        else resolve_effective_absolute_bounds(
            concrete_absolute_floors=_base_floors(asset),
            requirements=asset.route_envelope_requirements,
            bindings=arguments["route_bindings"],
            catalog=arguments["envelope_catalog"],
        )
    )
    if type(resolution) is NoEvidence:
        bounds = _partial_bounds(arguments, resolution)
        refusal = resolution if refusal is None else refusal
    else:
        bounds = _base_floors(asset) if resolution is None else resolution.effective_absolute_floors
    scope = arguments.get("calibrated_scope")
    return _RoleResolution(
        calibrated, bounds, refusal, False if scope is None else scope.flushes_subnormals
    )


def _calibrated_role(
    arguments: OptimizerApplyComparisonArguments, family: str, name: str, digest: str
) -> CalibratedRoleTolerance | NoEvidence | None:
    resolved = resolve_calibrated_comparisons(
        arguments.get("calibrated_scope"), ((family, name),), digest
    )
    return resolved if type(resolved) is NoEvidence else resolved[name]


def _partial_bounds(
    arguments: OptimizerApplyComparisonArguments, refusal: NoEvidence
) -> Mapping[str, float | NoEvidence]:
    """Resolve all remaining terms together, without excusing the original global refusal."""
    asset = arguments["asset"]
    missing = frozenset(refusal.unresolved_requirement_ids)
    resolved = resolve_effective_absolute_bounds(
        concrete_absolute_floors=_base_floors(asset),
        requirements=tuple(
            row for row in asset.route_envelope_requirements if row.requirement_id not in missing
        ),
        bindings=tuple(
            row for row in arguments["route_bindings"] if row.requirement_id not in missing
        ),
        catalog=arguments["envelope_catalog"],
    )
    if type(resolved) is NoEvidence:
        raise CanonicalReferenceError("resolved optimizer route subset remains unresolved")
    bounds: dict[str, float | NoEvidence] = dict(resolved.effective_absolute_floors)
    for name in bounds:
        details = tuple(
            row.requirement_id
            for row in asset.route_envelope_requirements
            if row.target_comparison_id == name and row.requirement_id in missing
        )
        if details:
            bounds[name] = NoEvidence(
                status="no_evidence",
                reason_id=refusal.reason_id,
                unresolved_requirement_ids=tuple(sorted(details, key=str.encode)),
            )
    return bounds


def _whole_result(
    observed: list[tuple[str, OptimizerRoleDiagnostic]],
    exact_failures: tuple[str, ...],
    refusal: NoEvidence | None,
) -> ToleranceComparisonResult:
    gross_failures = tuple(
        item
        for _name, item in observed
        if isinstance(item, NumericComparisonDiagnostic)
        and "gross_error_on_no_evidence" in item.failure_reason_ids
    )
    if gross_failures:
        return ToleranceComparisonVerdict(
            status="fail", comparisons=gross_failures, exact_failure_reason_ids=exact_failures
        )
    if refusal is not None:
        return _no_evidence(refusal.reason_id, refusal.unresolved_requirement_ids)
    diagnostics: list[NumericComparisonDiagnostic] = []
    for _name, item in observed:
        if type(item) is NoEvidence:
            return _no_evidence(item.reason_id, item.unresolved_requirement_ids)
        if type(item) is ComparisonNoEvidence:
            return item
        diagnostics.append(item)
    passed = all(item.passed for item in diagnostics) and not exact_failures
    return ToleranceComparisonVerdict(
        status="pass" if passed else "fail",
        comparisons=tuple(diagnostics),
        exact_failure_reason_ids=exact_failures,
    )


def compare_optimizer_apply_roles(
    *, collect_partial: bool = True, **arguments: Unpack[OptimizerApplyComparisonArguments]
) -> OptimizerApplyRoleComparison:
    """Judge roles once; partial diagnostics cannot override whole-asset admission.

    Whole-asset callers stop at the first prerequisite refusal; a checking-only
    caller may request independent partial rows while preserving that same global result.
    """
    state = _comparison_state(arguments)
    if type(state) is ComparisonNoEvidence:
        return OptimizerApplyRoleComparison(
            comparisons=(), whole_asset_result=state, exact_failure_reason_ids=()
        )
    resolution = _resolve_roles(arguments)
    observed = _parameter_diagnostics(state, resolution)
    observed.extend(_product_diagnostics(arguments["asset"], state, resolution))
    if not collect_partial and resolution.refusal is not None:
        return OptimizerApplyRoleComparison(
            comparisons=(),
            whole_asset_result=_whole_result(observed, (), resolution.refusal),
            exact_failure_reason_ids=(),
        )
    exact_failures = (
        *(
            ("exact_update_count",)
            if state.candidate_ages.update_count != state.golden_ages.update_count
            else ()
        ),
    )
    return OptimizerApplyRoleComparison(
        comparisons=tuple(observed),
        whole_asset_result=_whole_result(observed, exact_failures, resolution.refusal),
        exact_failure_reason_ids=exact_failures,
    )


def compare_optimizer_apply(
    **arguments: Unpack[OptimizerApplyComparisonArguments],
) -> ToleranceComparisonResult:
    """Preserve the original first-refusal result while using the one role judge."""
    return compare_optimizer_apply_roles(collect_partial=False, **arguments).whole_asset_result


__all__ = [
    "OptimizerApplyComparisonArguments",
    "OptimizerApplyRoleComparison",
    "OptimizerRoleDiagnostic",
    "compare_optimizer_apply",
    "compare_optimizer_apply_roles",
]
