"""Resolve finite H1-centered judge inputs; never produce a model result."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, cast, final

import numpy as np
from numpy.typing import NDArray

from ..data_type import Float64Tensor, immutable_float64_tensor
from ..errors import CanonicalReferenceError
from ..tensorpack import TensorDType
from . import gradient_row_evidence
from .gradient_row_evidence import (
    comparison_policy,
    gradient_row_diagnostic,
    resolve_gradient_row_evidence,
)
from .norm2 import upper_bound_norm2
from .tolerance_asset_records import GraphPhaseToleranceAsset
from .tolerance_calibration_records import (
    CalibratedComparisonDiagnostic,
    CalibratedRoleTolerance,
    CalibratedToleranceScope,
    _allowance,
    _candidate_store_matches,
    _canonical_reference,
    _count,
    authenticated_calibrated_comparison,
    calibrated_record_values,
    canonical_stored_record,
    require_center_allowance,
)
from .tolerance_calibration_store import calibrated_center_record, registered_calibration_rows
from .tolerance_comparison_identity import calibrated_comparison_id
from .tolerance_elementwise import apply_subnormal_flush, elementwise_allowance_limit
from .tolerance_numeric import (
    NumericComparisonDiagnostic,
    compare_gradient_rows,
    numeric_comparison_diagnostic,
)
from .tolerance_resolution import NoEvidence

CALIBRATION_PATH = "spec/assets/tolerance/calibration.json"
_CANONICAL_INPUT_PARTS = 2


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class GradientRowOperands:
    """Named canonical, center, and candidate matrices for row-gradient checks."""

    canonical: Float64Tensor
    center: Float64Tensor
    candidate: Float64Tensor


def _exact_fp32_sha256(tensor: Float64Tensor, expected_shape: tuple[int, int]) -> str | None:
    if (
        not isinstance(tensor, np.ndarray)
        or tensor.dtype != np.dtype(np.float64)
        or tensor.shape != expected_shape
        or not bool(np.isfinite(tensor).all())
    ):
        return None
    with np.errstate(over="ignore", invalid="ignore"):
        encoded = np.ascontiguousarray(tensor, dtype="<f4")
        decoded = encoded.astype(np.float64)
    if not np.array_equal(
        np.ascontiguousarray(tensor).view(np.uint64),
        np.ascontiguousarray(decoded).view(np.uint64),
    ):
        return None
    return hashlib.sha256(encoded.tobytes()).hexdigest()


def apply_gradient_row_check(
    scope: CalibratedToleranceScope | None,
    name: str,
    operands: GradientRowOperands,
    diagnostic: NumericComparisonDiagnostic,
) -> NumericComparisonDiagnostic | NoEvidence:
    """Authenticate FP32 operands, evaluate row bounds, and join plain evidence records."""
    try:
        evidence = resolve_gradient_row_evidence(scope, name)
        if evidence is None:
            return diagnostic
        if _exact_fp32_sha256(operands.center, evidence.shape) != evidence.center_payload_sha256:
            raise CanonicalReferenceError("gradient-row center payload identity differs")
        canonical_matches = (
            _exact_fp32_sha256(operands.canonical, evidence.shape)
            == evidence.canonical_payload_sha256
        )
        flushes = False if scope is None else scope.flushes_subnormals
        return gradient_row_diagnostic(
            evidence,
            rows=compare_gradient_rows(
                operands.center,
                operands.candidate,
                evidence.bounds,
                flushes_subnormals=flushes,
            ),
            canonical_matches=canonical_matches,
            diagnostic=diagnostic,
        )
    except (OSError, CanonicalReferenceError, KeyError, TypeError, ValueError) as error:
        return NoEvidence(
            status="no_evidence",
            reason_id="gradient_row_evidence_unavailable",
            unresolved_requirement_ids=(str(error),),
        )


def _missing(reason: str, *details: str) -> NoEvidence:
    return NoEvidence(status="no_evidence", reason_id=reason, unresolved_requirement_ids=details)


def _registry_payload(root: Path) -> bytes:
    path = root / CALIBRATION_PATH
    if (
        root.resolve(strict=True) != root
        or any(value.is_symlink() for value in (path, *path.parents[:3]))
        or not path.is_file()
    ):
        raise CanonicalReferenceError("calibrated registry must be a regular non-symlink file")
    return path.read_bytes()


def _wrong_answer_refusal(
    scope: CalibratedToleranceScope,
    policy: Mapping[str, Any],
    comparison_roles: tuple[tuple[str, str], ...],
) -> NoEvidence | None:
    """Apply only the policy's finite failed-control inventory, never a dtype-wide rule."""
    for identity in policy["normative_value"]["scope"]["not_checked_inventory"]:
        if (
            identity[:4] == [*scope.case_identity, scope.phase_id]
            and (identity[4], calibrated_comparison_id(identity[4], identity[5]))
            in comparison_roles
        ):
            return _missing("wrong_answer_control_not_rejected", *identity)
    return None


def resolve_calibrated_role(
    scope: CalibratedToleranceScope,
    family: str,
    name: str,
    owning_asset_sha256: str,
) -> CalibratedRoleTolerance | NoEvidence | None:
    """Select exact calibrated tuples; None selects the current analytic law."""

    key = scope.role_identity(family, name)
    try:
        active_policy = comparison_policy(scope.source_root)
        policy = cast(dict[str, Any], active_policy)
        refusal = _wrong_answer_refusal(
            scope, policy, ((family, calibrated_comparison_id(family, name)),)
        )
        if refusal is not None:
            return refusal
        selected = {
            tuple(row) for row in policy["normative_value"]["scope"]["calibrated_inventory"]
        }
        if key not in selected:
            return None
        rows = registered_calibration_rows(_registry_payload(scope.source_root))
        if set(rows) != selected:
            raise CanonicalReferenceError("calibrated inventory identity differs")
        row = rows[key]
        if row["owning_asset_sha256"] != owning_asset_sha256:
            return _missing("calibrated_owning_asset_identity", *key)
        if row["control_screen_met"] is not True:
            return _missing(
                "calibrated_required_control_evidence", *key, *cast(list[str], row["control_gaps"])
            )
        center, canonical = (
            calibrated_center_record(scope, row, name),
            _canonical_reference(row["canonical"]),
        )
        if canonical.name != name or (
            center is not None
            and (center.name, center.dtype, center.shape)
            != (
                canonical.name,
                canonical.dtype,
                canonical.shape,
            )
        ):
            raise CanonicalReferenceError("calibrated center role identity differs")
        if row["check_type"] not in ("rms", "zero", "cohort"):
            raise CanonicalReferenceError("calibrated check type differs")
        limit, distance, maximum, floor = _allowance(row)
        permitted, original = _count(row, canonical)
        label = row["disclosure"]
        if label is not None and type(label) is not str:
            raise CanonicalReferenceError("calibrated disclosure differs")
        return CalibratedRoleTolerance(
            identity=key,
            scope=scope,
            owning_asset_sha256=owning_asset_sha256,
            comparison_id=cast(str, row["comparison_id"]),
            canonical=canonical,
            center=center,
            exact_kind=None
            if row["check_type"] == "rms"
            else cast(Literal["zero", "cohort"], row["check_type"]),
            limit=limit,
            maximum_rms_error=distance,
            maximum_store_error=maximum,
            floor=floor,
            permitted_count=permitted,
            analytic_permitted_count=original,
            disclosures=() if label is None else (label,),
        )
    except (OSError, CanonicalReferenceError, KeyError, ValueError, TypeError) as error:
        return _missing("calibrated_asset_evidence_unavailable", str(error))


def _role_record_matches(role: object) -> bool:
    if type(role) is not CalibratedRoleTolerance:
        return False
    try:
        authenticated = resolve_calibrated_role(
            role.scope, role.family, role.stored_name, role.owning_asset_sha256
        )
    except CanonicalReferenceError, IndexError, TypeError, ValueError:
        return False
    return authenticated == role


def calibrated_tensor_diagnostic(
    role: CalibratedRoleTolerance,
    canonical_input: tuple[Float64Tensor, NDArray[np.uint16] | None],
    candidate: Float64Tensor,
    *,
    candidate_bf16_codes: NDArray[np.uint16] | None = None,
    owning_asset: GraphPhaseToleranceAsset | None = None,
) -> NumericComparisonDiagnostic | NoEvidence:
    """Check C identity, exact/discrete laws, H1 RMS + L_inf, and installed gradient rows."""

    if not _role_record_matches(role):
        return _missing("calibrated_role_record_identity")
    try:
        if type(canonical_input) is not tuple or len(canonical_input) != _CANONICAL_INPUT_PARTS:
            raise CanonicalReferenceError("calibrated canonical input contract differs")
        canonical, canonical_bf16_codes = canonical_input
        canonical_record = canonical_stored_record(role.canonical, canonical, canonical_bf16_codes)
        center_record = canonical_record if role.center is None else role.center
        require_center_allowance(role, center_record)
    except CanonicalReferenceError, TypeError, ValueError:
        return _missing("calibrated_canonical_store_identity", *role.identity)
    retained_c, _ = calibrated_record_values(canonical_record)
    center, codes = calibrated_record_values(center_record)
    if (
        candidate.dtype != np.dtype(np.float64)
        or candidate.shape != center.shape
        or (not _candidate_store_matches(center_record, candidate, candidate_bf16_codes))
    ):
        return _missing("calibrated_candidate_store_contract", *role.identity)
    try:
        comparison_asset = authenticated_calibrated_comparison(role, owning_asset)
    except CanonicalReferenceError, StopIteration:
        return _missing("calibrated_owning_discrete_asset", *role.identity)
    max_abs_limit = (
        None
        if role.exact_kind == "cohort"
        else elementwise_allowance_limit(
            center,
            role.maximum_store_error,
            "bf16" if center_record.dtype is TensorDType.BF16 else "fp32",
        )
    )
    try:
        diagnostic = numeric_comparison_diagnostic(
            comparison_id=role.comparison_id,
            golden=center,
            candidate=candidate,
            absolute_limit=role.limit,
            relative_accumulation_limit=None,
            golden_bf16_codes=codes,
            candidate_bf16_codes=candidate_bf16_codes,
            comparison_asset=comparison_asset,
            max_abs_limit=max_abs_limit,
            flushes_subnormals=role.scope.flushes_subnormals,
            _empirical_rms=True,
            _canonical_values=retained_c,
            _empirical_permitted_count=role.permitted_count,
        )
    except CanonicalReferenceError as error:
        return _missing("calibrated_numeric_evidence", str(error))
    if role.exact_kind == "cohort" and not np.array_equal(
        np.ascontiguousarray(candidate).view(np.uint64),
        np.ascontiguousarray(center).view(np.uint64),
    ):
        diagnostic = replace(
            diagnostic,
            passed=False,
            failure_reason_ids=(*diagnostic.failure_reason_ids, "exact_cohort_product"),
        )
    calibrated = _calibrated_measurements(role, center, candidate, diagnostic)
    return (
        apply_gradient_row_check(
            role.scope,
            role.stored_name,
            GradientRowOperands(canonical=retained_c, center=center, candidate=candidate),
            calibrated,
        )
        if role.family == "graph"
        and gradient_row_evidence.GRADIENT_ROW_CALIBRATION_SHA256 is not None
        else calibrated
    )


def _calibrated_measurements(
    role: CalibratedRoleTolerance,
    center: Float64Tensor,
    candidate: Float64Tensor,
    diagnostic: NumericComparisonDiagnostic,
) -> CalibratedComparisonDiagnostic:
    adjusted = apply_subnormal_flush(
        center, candidate, flushes_subnormals=role.scope.flushes_subnormals
    )
    return CalibratedComparisonDiagnostic(
        **{
            item.name: getattr(diagnostic, item.name)
            for item in fields(NumericComparisonDiagnostic)
        },
        role_identity=role.identity,
        center_payload_sha256=role.canonical.payload_sha256
        if role.center is None
        else hashlib.sha256(role.center.payload).hexdigest(),
        canonical_payload_sha256=role.canonical.payload_sha256,
        reference_l2_norm=upper_bound_norm2(center, "calibrated H1"),
        error_l2_norm=(
            upper_bound_norm2(
                immutable_float64_tensor(
                    np.asarray(adjusted - center, dtype=np.float64).reshape(center.shape)
                ),
                "calibrated error",
            )
            if bool(np.isfinite(candidate).all())
            else None
        ),
        maximum_profile_rms_error=role.maximum_rms_error,
        maximum_profile_store_error=role.maximum_store_error,
        profile_margin=0.10 * role.maximum_rms_error,
        observed_margin=(
            role.limit - diagnostic.error_norm if bool(np.isfinite(candidate).all()) else None
        ),
        storage_floor=role.floor,
        element_count=center.size,
        disclosures=role.disclosures,
    )


def resolve_calibrated_comparisons(
    scope: CalibratedToleranceScope | None,
    comparison_roles: tuple[tuple[str, str], ...],
    owning_asset_sha256: str,
) -> Mapping[str, CalibratedRoleTolerance | None] | NoEvidence:
    """Bind existing comparator IDs to retained stored names, without inferred spelling rules."""

    result: dict[str, CalibratedRoleTolerance | None] = {}
    if scope is None:
        return MappingProxyType({name: None for _, name in comparison_roles})
    try:
        active_policy = comparison_policy(scope.source_root)
        policy = cast(dict[str, Any], active_policy)
        refusal = _wrong_answer_refusal(scope, policy, comparison_roles)
        if refusal is not None:
            return refusal
        selected = policy["normative_value"]["scope"]["calibrated_inventory"]
        selected_roles = [
            identity
            for identity in selected
            if identity[:4] == [*scope.case_identity, scope.phase_id]
            and (identity[4], calibrated_comparison_id(identity[4], identity[5]))
            in comparison_roles
        ]
        if not selected_roles:
            return MappingProxyType({name: None for _, name in comparison_roles})
        rows = registered_calibration_rows(_registry_payload(scope.source_root))
        if set(rows) != {tuple(identity) for identity in selected}:
            raise CanonicalReferenceError("calibrated inventory identity differs")
        for family, name in comparison_roles:
            matches = [
                key
                for key, row in rows.items()
                if (
                    key[:5] == (*scope.case_identity, scope.phase_id, family)
                    and row["comparison_id"] == name
                )
            ]
            if len(matches) > 1:
                raise CanonicalReferenceError("calibrated comparison identity is duplicated")
            if not matches:
                result[name] = None
                continue
            role = resolve_calibrated_role(scope, family, matches[0][5], owning_asset_sha256)
            if type(role) is NoEvidence:
                return role
            result[name] = role
    except (OSError, CanonicalReferenceError, KeyError, ValueError, TypeError) as error:
        return _missing("calibrated_asset_evidence_unavailable", str(error))
    return MappingProxyType(result)


__all__ = [
    "CalibratedRoleTolerance",
    "CalibratedToleranceScope",
    "calibrated_record_values",
    "calibrated_tensor_diagnostic",
    "resolve_calibrated_comparisons",
    "resolve_calibrated_role",
]
