"""Persisted native observations wired to the existing canonical TOL judges, not new bounds."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypedDict, Unpack

from ..errors import CanonicalReferenceError
from ..tensorpack import TensorDType, TensorRecord
from .elementary_envelope import ElementaryEnvelopeCatalog
from .tolerance_asset_codec import encode_tolerance_asset, tolerance_asset_sha256
from .tolerance_asset_records import GraphPhaseToleranceAsset
from .tolerance_asset_validation import validate_tolerance_asset
from .tolerance_calibration import (
    CalibratedToleranceScope,
    calibrated_record_values,
    calibrated_tensor_diagnostic,
    resolve_calibrated_role,
)
from .tolerance_numeric import (
    NumericComparisonDiagnostic,
    gross_error_diagnostic,
    numeric_comparison_diagnostic,
)
from .tolerance_resolution import (
    ElementaryRouteBinding,
    NoEvidence,
    resolve_effective_absolute_bounds,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class NativeGraphRoleJudgment:
    """Keep every persisted role's independent outcome, including unresolved evidence."""

    stored_name: str
    result: NumericComparisonDiagnostic | NoEvidence


class NativeGraphComparisonArguments(TypedDict):
    asset: GraphPhaseToleranceAsset
    canonical_records: tuple[TensorRecord, ...]
    observed_records: tuple[TensorRecord, ...]
    comparison_ids: Mapping[str, str]
    scope: CalibratedToleranceScope
    route_bindings: tuple[ElementaryRouteBinding, ...]
    envelope_catalog: ElementaryEnvelopeCatalog


def _records(records: tuple[TensorRecord, ...], owner: str) -> Mapping[str, TensorRecord]:
    if type(records) is not tuple or not records:
        raise CanonicalReferenceError(f"native graph {owner} inventory is empty or untyped")
    result: dict[str, TensorRecord] = {}
    for record in records:
        if type(record) is not TensorRecord or record.name in result or not record.payload:
            raise CanonicalReferenceError(f"native graph {owner} role is invalid or repeated")
        if record.dtype not in (TensorDType.FP32, TensorDType.BF16):
            raise CanonicalReferenceError(f"native graph {owner} storage dtype differs")
        result[record.name] = record
    return result


def _require_contracts(
    canonical: Mapping[str, TensorRecord],
    observed: Mapping[str, TensorRecord],
    comparison_ids: Mapping[str, str],
    asset: GraphPhaseToleranceAsset,
) -> None:
    if canonical.keys() != observed.keys() or canonical.keys() != comparison_ids.keys():
        raise CanonicalReferenceError("native graph mandatory persisted role closure differs")
    comparisons = {row.comparison_id: row for row in asset.comparisons}
    for name, record in canonical.items():
        actual = observed[name]
        comparison = comparisons.get(comparison_ids[name])
        if (
            comparison is None
            or record.shape != comparison.shape
            or (record.dtype is TensorDType.BF16) != (comparison.numeric_mode == "bf16")
            or (actual.dtype, actual.shape) != (record.dtype, record.shape)
        ):
            raise CanonicalReferenceError("native graph exact dtype or shape differs")


def compare_native_graph_roles(
    **arguments: Unpack[NativeGraphComparisonArguments],
) -> tuple[NativeGraphRoleJudgment, ...]:
    """Evaluate native graph role comparisons through the shared reference judge.

    The authenticated manifest owns the persisted inventory, which is deliberately smaller than
    the analytic trace inventory. Calibrated refusals never fall back to uncalibrated bounds;
    unselected roles use the asset's effective-bound resolution, including its unresolved
    elementary-route refusal.
    """

    asset, scope = arguments["asset"], arguments["scope"]
    comparison_ids = arguments["comparison_ids"]
    validate_tolerance_asset(asset)
    if scope.numeric_mode != asset.numeric_mode:
        raise CanonicalReferenceError("native graph asset numeric mode differs")
    canonical = _records(arguments["canonical_records"], "canonical")
    observed = _records(arguments["observed_records"], "observed")
    _require_contracts(canonical, observed, comparison_ids, asset)
    comparisons = {row.comparison_id: row for row in asset.comparisons}
    owning_digest = tolerance_asset_sha256(encode_tolerance_asset(asset))
    calibrated = {
        name: resolve_calibrated_role(scope, "graph", name, owning_digest) for name in canonical
    }
    resolution = (
        resolve_effective_absolute_bounds(
            concrete_absolute_floors={
                row.comparison_id: row.concrete_absolute_floor for row in asset.comparisons
            },
            requirements=asset.route_envelope_requirements,
            bindings=arguments["route_bindings"],
            catalog=arguments["envelope_catalog"],
        )
        if any(role is None for role in calibrated.values())
        else None
    )
    judgments: list[NativeGraphRoleJudgment] = []
    ftz = scope.flushes_subnormals
    for name, record in canonical.items():
        role, cid = calibrated[name], comparison_ids[name]
        canonical_values, canonical_codes = calibrated_record_values(record)
        candidate_values, candidate_codes = calibrated_record_values(observed[name])
        result: NumericComparisonDiagnostic | NoEvidence
        if type(role) is NoEvidence:
            gross = gross_error_diagnostic(
                cid, canonical_values, candidate_values, flushes_subnormals=ftz
            )
            result = role if gross is None else gross
        elif role is not None:
            if role.comparison_id != cid:
                raise CanonicalReferenceError("native graph stored-to-trace role identity differs")
            result = calibrated_tensor_diagnostic(
                role,
                (canonical_values, canonical_codes),
                candidate_values,
                candidate_bf16_codes=candidate_codes,
                owning_asset=asset,
            )
        elif type(resolution) is NoEvidence:
            gross = gross_error_diagnostic(
                cid, canonical_values, candidate_values, flushes_subnormals=ftz
            )
            result = resolution if gross is None else gross
        else:
            if resolution is None:
                raise CanonicalReferenceError(
                    "native graph unselected role has no effective-bound resolution"
                )
            comparison = comparisons[cid]
            result = numeric_comparison_diagnostic(
                comparison_id=comparison.comparison_id,
                golden=canonical_values,
                candidate=candidate_values,
                absolute_limit=resolution.effective_absolute_floors[comparison.comparison_id],
                relative_accumulation_limit=comparison.relative_accumulation_limit,
                golden_bf16_codes=canonical_codes,
                candidate_bf16_codes=candidate_codes,
                comparison_asset=comparison if record.dtype is TensorDType.BF16 else None,
                flushes_subnormals=ftz,
            )
        judgments.append(NativeGraphRoleJudgment(stored_name=name, result=result))
    return tuple(judgments)
