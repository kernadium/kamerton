"""Strict RFC-8785 codec for persisted optimizer-apply TOL-001 assets."""

import re

import numpy as np

from ...configuration.json_fields import (
    require_array,
    require_closed_fields,
    require_nonempty_string,
    require_nonnegative_finite,
)
from ...data_type import Float64Tensor, immutable_float64_tensor
from ...diagnostics.elementary_envelope import ElementaryEvaluationDtype, ElementaryUlpCoefficient
from ...diagnostics.tolerance_contract import (
    OPTIMIZER_APPLY_TOLERANCE_KIND,
    ToleranceJsonCodecSpec,
    _parse_tolerance_json_integer,
    canonical_tolerance_bytes,
    decode_canonical_tolerance_json,
    tolerance_payload_sha256,
    unwrap_tolerance_payload,
    wrap_tolerance_payload,
)
from ...errors import CanonicalReferenceError
from .q8_tolerance_records import (
    MomentKind,
    Q8BlockReconstructionFloor,
    Q8MomentReconstructionFloor,
)
from .tolerance_asset_validation import validate_optimizer_tolerance_asset
from .tolerance_types import (
    ElementaryRoute,
    OptimizerApplyToleranceAsset,
    OptimizerRouteEnvelopeRequirement,
    OptimizerTensorTolerance,
)

_CANONICAL_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)\Z", flags=re.ASCII)
_UINT32_MAXIMUM, _UINT64_MAXIMUM = 0xFFFF_FFFF, 0xFFFF_FFFF_FFFF_FFFF
_OPTIMIZER_JSON_SPEC = ToleranceJsonCodecSpec(
    role="optimizer tolerance",
    payload_role="optimizer tolerance payload",
    utf8_role="optimizer tolerance asset",
    field_role="optimizer tolerance",
    bytes_role="optimizer tolerance",
    invalid_json_message="optimizer tolerance payload must be valid JSON",
    parse_int=_parse_tolerance_json_integer,
)


def _block_json(block: Q8BlockReconstructionFloor) -> dict[str, object]:
    return {
        "absolute_limit": block.absolute_limit,
        "block_number": str(block.block_number),
        "golden_scale_bits": block.golden_scale_bits,
        "per_coordinate_absolute_limits": block.per_coordinate_absolute_limits.tolist(),
        "physical_reason_id": block.physical_reason_id,
        "reachable_scale_bits": list(block.reachable_scale_bits),
        "start_flat_index": str(block.start_flat_index),
        "stop_flat_index": str(block.stop_flat_index),
    }


def _q8_json(q8: Q8MomentReconstructionFloor) -> dict[str, object]:
    return {
        "absolute_limit": q8.absolute_limit,
        "blocks": [_block_json(block) for block in q8.blocks],
        "code_distance_is_diagnostic_only": q8.code_distance_is_diagnostic_only,
        "kind": q8.kind,
        "per_coordinate_absolute_limits": q8.per_coordinate_absolute_limits.tolist(),
        "physical_reason_id": q8.physical_reason_id,
        "scale_distance_is_diagnostic_only": q8.scale_distance_is_diagnostic_only,
        "shape": list(q8.shape),
    }


def _tensor_json(row: OptimizerTensorTolerance) -> dict[str, object]:
    reconstruction = row.q8_reconstruction
    return {
        "comparison_id": row.comparison_id,
        "concrete_absolute_floor": row.concrete_absolute_floor,
        "per_coordinate_absolute_limits": row.per_coordinate_absolute_limits.tolist(),
        "physical_reason_ids": list(row.physical_reason_ids),
        "q8_reconstruction": None if reconstruction is None else _q8_json(reconstruction),
        "shape": list(row.shape),
    }


def _coefficient_json(coefficient: ElementaryUlpCoefficient) -> dict[str, object]:
    return {
        "absolute_contribution_per_ulp": coefficient.absolute_contribution_per_ulp,
        "evaluation_dtype": coefficient.evaluation_dtype,
        "propagation_coefficient": coefficient.propagation_coefficient,
        "result_quantum_norm": coefficient.result_quantum_norm,
    }


def _route_json(route: OptimizerRouteEnvelopeRequirement) -> dict[str, object]:
    return {
        "base_floor_overlap_reason_id": route.base_floor_overlap_reason_id,
        "catalog_series_id": route.catalog_series_id,
        "function_family": route.function_family,
        "physical_reason_id": route.physical_reason_id,
        "requirement_id": route.requirement_id,
        "route_id": route.route_id,
        "target_comparison_id": route.target_comparison_id,
        "ulp_coefficients": [_coefficient_json(item) for item in route.ulp_coefficients],
    }


def _payload_json(asset: OptimizerApplyToleranceAsset) -> dict[str, object]:
    if type(asset) is not OptimizerApplyToleranceAsset:
        raise CanonicalReferenceError("optimizer tolerance asset must use its exact type")
    validate_optimizer_tolerance_asset(asset)
    return {
        "asset_version": asset.asset_version,
        "exact_update_count": str(asset.exact_update_count),
        "first_beta_product": _tensor_json(asset.first_beta_product),
        "first_moments": [_tensor_json(row) for row in asset.first_moments],
        "master_parameters": [_tensor_json(row) for row in asset.master_parameters],
        "route_envelope_requirements": list(map(_route_json, asset.route_envelope_requirements)),
        "second_beta_product": _tensor_json(asset.second_beta_product),
        "second_moments": [_tensor_json(row) for row in asset.second_moments],
        "tolerance_decision_id": asset.tolerance_decision_id,
    }


def optimizer_tolerance_asset_to_json(asset: OptimizerApplyToleranceAsset) -> dict[str, object]:
    """Map one validated optimizer asset to the shared closed tolerance wrapper."""

    return wrap_tolerance_payload(OPTIMIZER_APPLY_TOLERANCE_KIND, _payload_json(asset))


def _canonical_bytes(value: object) -> bytes:
    return canonical_tolerance_bytes(value, role="optimizer tolerance asset")


def encode_optimizer_tolerance_asset(asset: OptimizerApplyToleranceAsset) -> bytes:
    """Encode one optimizer asset as canonical JSON without a trailing newline."""

    return _canonical_bytes(optimizer_tolerance_asset_to_json(asset))


def optimizer_tolerance_asset_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 of exact optimizer-tolerance bytes."""

    return tolerance_payload_sha256(payload, payload_role="optimizer tolerance payload")


def _boolean(value: object, role: str) -> bool:
    if type(value) is not bool:
        raise CanonicalReferenceError(f"{role} must be a boolean")
    return value


def _integer(value: object, role: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise CanonicalReferenceError(f"{role} is outside its unsigned range")
    return value


def _decimal(value: object, role: str, maximum: int = _UINT64_MAXIMUM) -> int:
    if type(value) is not str or _CANONICAL_DECIMAL.fullmatch(value) is None:
        raise CanonicalReferenceError(f"{role} must be canonical unsigned decimal")
    maximum_text = str(maximum)
    if len(value) > len(maximum_text) or (len(value) == len(maximum_text) and value > maximum_text):
        raise CanonicalReferenceError(f"{role} is outside its unsigned range")
    return int(value)


def _shape(value: object, role: str) -> tuple[int, ...]:
    if type(value) is not list or not value:
        raise CanonicalReferenceError(f"{role} must be a nonempty shape array")
    return tuple(_integer(item, f"{role} dimension", _UINT32_MAXIMUM) for item in value)


def _numeric_tree(value: object, role: str) -> None:
    if type(value) is list:
        for item in value:
            _numeric_tree(item, role)
        return
    require_nonnegative_finite(value, role)


def _tensor(value: object, shape: tuple[int, ...], role: str) -> Float64Tensor:
    if type(value) is not list:
        raise CanonicalReferenceError(f"{role} must be a numeric tensor array")
    _numeric_tree(value, role)
    try:
        tensor = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as error:
        raise CanonicalReferenceError(f"{role} must be a numeric tensor array") from error
    if tensor.shape != shape:
        raise CanonicalReferenceError(f"{role} shape does not match")
    if bool(((tensor == 0.0) & np.signbit(tensor)).any()):
        raise CanonicalReferenceError(f"{role} must use positive zero")
    return immutable_float64_tensor(tensor)


def _string_tuple(value: object, role: str) -> tuple[str, ...]:
    return tuple(require_nonempty_string(item, role) for item in require_array(value, role))


def _moment_kind(value: object) -> MomentKind:
    if value not in ("signed_first_moment", "unsigned_second_moment"):
        raise CanonicalReferenceError("q8 moment kind is unsupported")
    return value


def _route_family(value: object) -> ElementaryRoute:
    if value not in ("division", "sqrt"):
        raise CanonicalReferenceError("optimizer route family is unsupported")
    return value


def _route_dtype(value: object) -> ElementaryEvaluationDtype:
    if value not in ("binary32", "binary64"):
        raise CanonicalReferenceError("optimizer route evaluation dtype is unsupported")
    return value


def _block(value: object) -> Q8BlockReconstructionFloor:
    document = require_closed_fields(value, Q8BlockReconstructionFloor, "q8 block")
    start = _decimal(document["start_flat_index"], "q8 block start")
    stop = _decimal(document["stop_flat_index"], "q8 block stop")
    if stop < start:
        raise CanonicalReferenceError("q8 block stop precedes its start")
    reachable_value = require_array(document["reachable_scale_bits"], "q8 reachable scales")
    return Q8BlockReconstructionFloor(
        block_number=_decimal(document["block_number"], "q8 block number"),
        start_flat_index=start,
        stop_flat_index=stop,
        golden_scale_bits=_integer(
            document["golden_scale_bits"], "q8 golden scale bits", _UINT32_MAXIMUM
        ),
        reachable_scale_bits=tuple(
            _integer(item, "q8 reachable scale bits", _UINT32_MAXIMUM) for item in reachable_value
        ),
        per_coordinate_absolute_limits=_tensor(
            document["per_coordinate_absolute_limits"],
            (stop - start,),
            "q8 block floors",
        ),
        absolute_limit=require_nonnegative_finite(
            document["absolute_limit"], "q8 block absolute limit"
        ),
        physical_reason_id=require_nonempty_string(
            document["physical_reason_id"], "q8 block reason"
        ),
    )


def _q8(value: object) -> Q8MomentReconstructionFloor | None:
    if value is None:
        return None
    document = require_closed_fields(value, Q8MomentReconstructionFloor, "q8 reconstruction")
    shape = _shape(document["shape"], "q8 shape")
    blocks_value = require_array(document["blocks"], "q8 blocks")
    return Q8MomentReconstructionFloor(
        kind=_moment_kind(document["kind"]),
        shape=shape,
        blocks=tuple(_block(item) for item in blocks_value),
        per_coordinate_absolute_limits=_tensor(
            document["per_coordinate_absolute_limits"], shape, "q8 moment floors"
        ),
        absolute_limit=require_nonnegative_finite(
            document["absolute_limit"], "q8 moment absolute limit"
        ),
        code_distance_is_diagnostic_only=_boolean(
            document["code_distance_is_diagnostic_only"], "q8 code-distance policy"
        ),
        scale_distance_is_diagnostic_only=_boolean(
            document["scale_distance_is_diagnostic_only"], "q8 scale-distance policy"
        ),
        physical_reason_id=require_nonempty_string(
            document["physical_reason_id"], "q8 moment reason"
        ),
    )


def _tensor_row(value: object) -> OptimizerTensorTolerance:
    document = require_closed_fields(value, OptimizerTensorTolerance, "optimizer comparison")
    shape = _shape(document["shape"], "optimizer comparison shape")
    return OptimizerTensorTolerance(
        comparison_id=require_nonempty_string(document["comparison_id"], "optimizer comparison ID"),
        shape=shape,
        per_coordinate_absolute_limits=_tensor(
            document["per_coordinate_absolute_limits"], shape, "optimizer comparison floors"
        ),
        concrete_absolute_floor=require_nonnegative_finite(
            document["concrete_absolute_floor"], "optimizer concrete floor"
        ),
        q8_reconstruction=_q8(document["q8_reconstruction"]),
        physical_reason_ids=_string_tuple(document["physical_reason_ids"], "optimizer reasons"),
    )


def _coefficient(value: object) -> ElementaryUlpCoefficient:
    document = require_closed_fields(
        value, ElementaryUlpCoefficient, "optimizer route ULP coefficient"
    )
    return ElementaryUlpCoefficient(
        evaluation_dtype=_route_dtype(document["evaluation_dtype"]),
        result_quantum_norm=require_nonnegative_finite(
            document["result_quantum_norm"], "optimizer result quantum"
        ),
        propagation_coefficient=require_nonnegative_finite(
            document["propagation_coefficient"], "optimizer propagation coefficient"
        ),
        absolute_contribution_per_ulp=require_nonnegative_finite(
            document["absolute_contribution_per_ulp"], "optimizer contribution per ULP"
        ),
    )


def _route(value: object) -> OptimizerRouteEnvelopeRequirement:
    document = require_closed_fields(value, OptimizerRouteEnvelopeRequirement, "optimizer route")
    return OptimizerRouteEnvelopeRequirement(
        requirement_id=require_nonempty_string(
            document["requirement_id"], "optimizer requirement ID"
        ),
        route_id=require_nonempty_string(document["route_id"], "optimizer route ID"),
        function_family=_route_family(document["function_family"]),
        target_comparison_id=require_nonempty_string(
            document["target_comparison_id"], "optimizer route target"
        ),
        ulp_coefficients=tuple(
            _coefficient(item)
            for item in require_array(document["ulp_coefficients"], "optimizer ULP coefficients")
        ),
        catalog_series_id=require_nonempty_string(
            document["catalog_series_id"], "optimizer catalog series"
        ),
        physical_reason_id=require_nonempty_string(
            document["physical_reason_id"], "optimizer route reason"
        ),
        base_floor_overlap_reason_id=(
            None
            if document["base_floor_overlap_reason_id"] is None
            else require_nonempty_string(
                document["base_floor_overlap_reason_id"], "optimizer route overlap reason"
            )
        ),
    )


def optimizer_tolerance_asset_from_json(value: object) -> OptimizerApplyToleranceAsset:
    """Reconstruct and validate one closed optimizer-tolerance wrapper."""

    document = require_closed_fields(
        unwrap_tolerance_payload(value, OPTIMIZER_APPLY_TOLERANCE_KIND),
        OptimizerApplyToleranceAsset,
        "optimizer tolerance asset",
    )
    asset = OptimizerApplyToleranceAsset(
        asset_version=require_nonempty_string(document["asset_version"], "optimizer asset version"),
        tolerance_decision_id=require_nonempty_string(
            document["tolerance_decision_id"], "decision ID"
        ),
        master_parameters=tuple(
            _tensor_row(item)
            for item in require_array(document["master_parameters"], "master parameters")
        ),
        first_moments=tuple(
            _tensor_row(item) for item in require_array(document["first_moments"], "first moments")
        ),
        second_moments=tuple(
            _tensor_row(item)
            for item in require_array(document["second_moments"], "second moments")
        ),
        first_beta_product=_tensor_row(document["first_beta_product"]),
        second_beta_product=_tensor_row(document["second_beta_product"]),
        exact_update_count=_decimal(document["exact_update_count"], "exact update_count"),
        route_envelope_requirements=tuple(
            _route(item)
            for item in require_array(document["route_envelope_requirements"], "optimizer routes")
        ),
    )
    validate_optimizer_tolerance_asset(asset)
    return asset


def decode_optimizer_tolerance_asset(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> OptimizerApplyToleranceAsset:
    """Authenticate, strictly decode, and canonical-roundtrip one optimizer asset."""

    decoded = decode_canonical_tolerance_json(
        payload,
        expected_byte_count,
        expected_sha256,
        _OPTIMIZER_JSON_SPEC,
    )
    return optimizer_tolerance_asset_from_json(decoded)


__all__ = (
    "decode_optimizer_tolerance_asset",
    "encode_optimizer_tolerance_asset",
    "optimizer_tolerance_asset_from_json",
    "optimizer_tolerance_asset_sha256",
    "optimizer_tolerance_asset_to_json",
)
