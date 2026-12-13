"""Structural validation for decoded optimizer-apply TOL-001 assets."""

import math
from typing import Final, cast

import numpy as np

from ...configuration.json_fields import require_nonempty_string, require_nonnegative_finite
from ...data_type import Float64Tensor
from ...diagnostics.elementary_envelope import validate_elementary_route_requirement
from ...diagnostics.norm2 import norm2_is_covered
from ...errors import CanonicalReferenceError
from .q8_tolerance_records import (
    CODEC_BLOCK_SIZE,
    Q8BlockReconstructionFloor,
    Q8MomentReconstructionFloor,
)
from .tolerance_types import (
    OptimizerApplyToleranceAsset,
    OptimizerRouteEnvelopeRequirement,
    OptimizerTensorTolerance,
)

_UINT32_MAXIMUM: Final = 0xFFFF_FFFF
_UINT64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_BASE_REASONS: Final = (
    "optimizer_dependency_propagation",
    "fp32_optimizer_operation_rounding",
)
_Q8_REASON: Final = "q8_data_dependent_reconstruction"


_finite_nonnegative = require_nonnegative_finite
_nonempty_string = require_nonempty_string


def _shape(value: object, role: str) -> tuple[int, ...]:
    if type(value) is not tuple or not value:
        raise CanonicalReferenceError(f"{role} must be a nonempty shape tuple")
    shape = value
    if any(type(dimension) is not int or dimension <= 0 for dimension in shape):
        raise CanonicalReferenceError(f"{role} dimensions must be positive integers")
    return shape


def _floor_tensor(value: object, shape: tuple[int, ...], role: str) -> Float64Tensor:
    valid = (
        type(value) is np.ndarray
        and value.dtype == np.dtype(np.float64)
        and value.shape == shape
        and value.size > 0
        and value.flags.c_contiguous
        and not value.flags.writeable
    )
    if not valid:
        raise CanonicalReferenceError(f"{role} must be an immutable contiguous binary64 floor")
    tensor = cast(Float64Tensor, value)
    if (
        not bool(np.isfinite(tensor).all())
        or bool((tensor < 0.0).any())
        or bool(((tensor == 0.0) & np.signbit(tensor)).any())
    ):
        raise CanonicalReferenceError(f"{role} must be finite, nonnegative, and positive-zero")
    return tensor


def _unsigned(value: object, role: str, maximum: int) -> int:
    if type(value) is not int or not 0 <= value <= maximum:
        raise CanonicalReferenceError(f"{role} is outside its unsigned range")
    return value


def _scale_bits(value: np.float32) -> int:
    return int(np.asarray(value).view(np.uint32).item())


def _expected_reachable_scale_bits(golden_bits: int) -> tuple[int, ...]:
    scale = np.asarray([golden_bits], dtype=np.uint32).view(np.float32)[0]
    if not bool(np.isfinite(scale)) or bool(np.signbit(scale)):
        raise CanonicalReferenceError("q8 golden scale bits must encode finite nonnegative fp32")
    with np.errstate(over="ignore", invalid="ignore"):
        candidates = (
            np.nextafter(scale, np.float32(-np.inf), dtype=np.float32),
            scale,
            np.nextafter(scale, np.float32(np.inf), dtype=np.float32),
        )
    return tuple(
        _scale_bits(candidate)
        for candidate in candidates
        if bool(np.isfinite(candidate)) and float(candidate) >= 0.0
    )


def _validate_q8_block(
    block: Q8BlockReconstructionFloor,
    *,
    expected_number: int,
    expected_start: int,
    tensor_size: int,
) -> int:
    if type(block) is not Q8BlockReconstructionFloor:
        raise CanonicalReferenceError("q8 block must use its exact record type")
    number = _unsigned(block.block_number, "q8 block number", _UINT64_MAXIMUM)
    start = _unsigned(block.start_flat_index, "q8 block start", _UINT64_MAXIMUM)
    stop = _unsigned(block.stop_flat_index, "q8 block stop", _UINT64_MAXIMUM)
    expected_stop = min(expected_start + CODEC_BLOCK_SIZE, tensor_size)
    if number != expected_number or start != expected_start or stop != expected_stop:
        raise CanonicalReferenceError("q8 blocks must provide exact consecutive tensor coverage")
    golden_bits = _unsigned(block.golden_scale_bits, "q8 golden scale bits", _UINT32_MAXIMUM)
    if type(block.reachable_scale_bits) is not tuple or not block.reachable_scale_bits:
        raise CanonicalReferenceError("q8 reachable scale bits must be a nonempty tuple")
    reachable = tuple(
        _unsigned(item, "q8 reachable scale bits", _UINT32_MAXIMUM)
        for item in block.reachable_scale_bits
    )
    if reachable != _expected_reachable_scale_bits(golden_bits):
        raise CanonicalReferenceError(
            "q8 reachable scales do not match the lawful fp32 neighborhood"
        )
    floor = _floor_tensor(
        block.per_coordinate_absolute_limits,
        (stop - start,),
        "q8 block coordinate floors",
    )
    absolute_limit = _finite_nonnegative(block.absolute_limit, "q8 block absolute limit")
    if not norm2_is_covered(absolute_limit, floor, "q8 block coordinate floors"):
        raise CanonicalReferenceError("q8 block absolute limit underbounds its coordinate L2 floor")
    if block.physical_reason_id != _Q8_REASON:
        raise CanonicalReferenceError("q8 block physical reason is invalid")
    return stop


def _validate_q8(
    q8: Q8MomentReconstructionFloor,
    shape: tuple[int, ...],
    expected_kind: str,
) -> Float64Tensor:
    if type(q8) is not Q8MomentReconstructionFloor:
        raise CanonicalReferenceError("q8 reconstruction must use its exact record type")
    if q8.kind != expected_kind or q8.shape != shape:
        raise CanonicalReferenceError("q8 moment kind or shape does not match its comparison")
    if type(q8.blocks) is not tuple or not q8.blocks:
        raise CanonicalReferenceError("q8 reconstruction blocks must be a nonempty tuple")
    tensor_size = math.prod(shape)
    expected_block_count = (tensor_size + CODEC_BLOCK_SIZE - 1) // CODEC_BLOCK_SIZE
    if len(q8.blocks) != expected_block_count:
        raise CanonicalReferenceError("q8 reconstruction has the wrong block count")
    stop = 0
    for number, block in enumerate(q8.blocks):
        stop = _validate_q8_block(
            block,
            expected_number=number,
            expected_start=stop,
            tensor_size=tensor_size,
        )
    if stop != tensor_size:
        raise CanonicalReferenceError("q8 reconstruction does not cover the complete tensor")
    floor = _floor_tensor(q8.per_coordinate_absolute_limits, shape, "q8 coordinate floors")
    joined = np.concatenate([block.per_coordinate_absolute_limits for block in q8.blocks]).reshape(
        shape
    )
    if not np.array_equal(joined.view(np.uint64), floor.view(np.uint64)):
        raise CanonicalReferenceError("q8 block floors do not reconstruct the moment floor")
    absolute_limit = _finite_nonnegative(q8.absolute_limit, "q8 moment absolute limit")
    if not norm2_is_covered(
        absolute_limit, floor, "q8 moment coordinate floors"
    ) or absolute_limit < max(block.absolute_limit for block in q8.blocks):
        raise CanonicalReferenceError("q8 moment absolute limit underbounds its child floors")
    if (
        q8.code_distance_is_diagnostic_only is not True
        or q8.scale_distance_is_diagnostic_only is not True
        or q8.physical_reason_id != _Q8_REASON
    ):
        raise CanonicalReferenceError("q8 diagnostic or physical-reason policy is invalid")
    return floor


def _validate_tensor(
    row: OptimizerTensorTolerance,
    *,
    expected_q8_kind: str | None,
    q8_permitted: bool,
) -> None:
    if type(row) is not OptimizerTensorTolerance:
        raise CanonicalReferenceError("optimizer comparison must use its exact record type")
    _nonempty_string(row.comparison_id, "optimizer comparison ID")
    shape = _shape(row.shape, "optimizer comparison shape")
    floor = _floor_tensor(
        row.per_coordinate_absolute_limits,
        shape,
        "optimizer comparison coordinate floors",
    )
    concrete_floor = _finite_nonnegative(
        row.concrete_absolute_floor, "optimizer concrete absolute floor"
    )
    if not norm2_is_covered(concrete_floor, floor, "optimizer comparison coordinate floors"):
        raise CanonicalReferenceError(
            "optimizer concrete floor underbounds its coordinate L2 floor"
        )
    q8 = row.q8_reconstruction
    if q8 is not None:
        if not q8_permitted or expected_q8_kind is None:
            raise CanonicalReferenceError("q8 reconstruction is not permitted on this comparison")
        q8_floor = _validate_q8(q8, shape, expected_q8_kind)
        if bool((floor < q8_floor).any()):
            raise CanonicalReferenceError("combined moment floor does not cover its q8 floor")
        if concrete_floor < q8.absolute_limit:
            raise CanonicalReferenceError("optimizer concrete floor underbounds its q8 child floor")
        expected_reasons: tuple[str, ...] = (*_BASE_REASONS, _Q8_REASON)
    else:
        expected_reasons = _BASE_REASONS
    if row.physical_reason_ids != expected_reasons:
        raise CanonicalReferenceError("optimizer comparison physical reasons are invalid")


def _parameter_base(comparison_id: str, suffix: str) -> str:
    if not comparison_id.endswith(suffix) or comparison_id == suffix:
        raise CanonicalReferenceError("optimizer comparison ID has the wrong role suffix")
    return comparison_id[: -len(suffix)]


def _validate_route(
    route: OptimizerRouteEnvelopeRequirement,
    master_ids: frozenset[str],
) -> tuple[str, str]:
    if type(route) is not OptimizerRouteEnvelopeRequirement:
        raise CanonicalReferenceError("optimizer route must use its exact record type")
    validate_elementary_route_requirement(route)
    if route.function_family not in ("division", "sqrt"):
        raise CanonicalReferenceError("optimizer route function family is unsupported")
    if route.target_comparison_id not in master_ids:
        raise CanonicalReferenceError("optimizer route target is not a master comparison")
    if len(route.ulp_coefficients) != 1 or route.ulp_coefficients[0].evaluation_dtype != "binary32":
        raise CanonicalReferenceError(
            "optimizer route must freeze exactly one binary32 coefficient"
        )
    if route.base_floor_overlap_reason_id != _BASE_REASONS[1]:
        raise CanonicalReferenceError("optimizer route must declare its conservative base overlap")
    return route.route_id, route.target_comparison_id


def _validate_parameter_groups(
    asset: OptimizerApplyToleranceAsset,
) -> tuple[frozenset[str], tuple[str, ...]]:
    sequences = (asset.master_parameters, asset.first_moments, asset.second_moments)
    if any(type(sequence) is not tuple or not sequence for sequence in sequences):
        raise CanonicalReferenceError(
            "optimizer parameter comparison groups must be nonempty tuples"
        )
    if not len(asset.master_parameters) == len(asset.first_moments) == len(asset.second_moments):
        raise CanonicalReferenceError("optimizer parameter comparison groups have unequal lengths")
    master_bases: list[str] = []
    first_bases: list[str] = []
    second_bases: list[str] = []
    for row in asset.master_parameters:
        _validate_tensor(row, expected_q8_kind=None, q8_permitted=False)
        master_bases.append(_parameter_base(row.comparison_id, ".master_parameter"))
    for row in asset.first_moments:
        _validate_tensor(row, expected_q8_kind="signed_first_moment", q8_permitted=True)
        first_bases.append(_parameter_base(row.comparison_id, ".first_moment"))
    for row in asset.second_moments:
        _validate_tensor(row, expected_q8_kind="unsigned_second_moment", q8_permitted=True)
        second_bases.append(_parameter_base(row.comparison_id, ".second_moment"))
    if master_bases != first_bases or master_bases != second_bases:
        raise CanonicalReferenceError("optimizer parameter comparison groups are not aligned")
    if len(set(master_bases)) != len(master_bases):
        raise CanonicalReferenceError("optimizer parameter comparison IDs are duplicated")
    return (
        frozenset(row.comparison_id for row in asset.master_parameters),
        tuple(row.comparison_id for group in sequences for row in group),
    )


def _validate_products(asset: OptimizerApplyToleranceAsset) -> tuple[str, str]:
    for product, expected_id in (
        (asset.first_beta_product, "optimizer_state.first_beta_product"),
        (asset.second_beta_product, "optimizer_state.second_beta_product"),
    ):
        _validate_tensor(product, expected_q8_kind=None, q8_permitted=False)
        if product.comparison_id != expected_id:
            raise CanonicalReferenceError("optimizer cohort-product comparison ID is invalid")
    return (
        asset.first_beta_product.comparison_id,
        asset.second_beta_product.comparison_id,
    )


def _validate_routes(asset: OptimizerApplyToleranceAsset, master_ids: frozenset[str]) -> None:
    if type(asset.route_envelope_requirements) is not tuple:
        raise CanonicalReferenceError("optimizer route requirements must be a tuple")
    route_keys = tuple(
        _validate_route(route, master_ids) for route in asset.route_envelope_requirements
    )
    requirement_ids = tuple(route.requirement_id for route in asset.route_envelope_requirements)
    if len(set(route_keys)) != len(route_keys) or len(set(requirement_ids)) != len(requirement_ids):
        raise CanonicalReferenceError("optimizer route requirements must be unique")


def validate_optimizer_tolerance_asset(asset: OptimizerApplyToleranceAsset) -> None:
    """Validate identity, comparison closure, q8 coverage, and open route functions."""

    if type(asset) is not OptimizerApplyToleranceAsset:
        raise CanonicalReferenceError("optimizer tolerance asset must use its exact type")
    if asset.asset_version != "tol001_optimizer_apply_asset_v1":
        raise CanonicalReferenceError("optimizer tolerance asset version is unsupported")
    if asset.tolerance_decision_id != "TOL-001":
        raise CanonicalReferenceError("optimizer tolerance decision binding is invalid")
    master_ids, parameter_ids = _validate_parameter_groups(asset)
    comparison_ids = (*parameter_ids, *_validate_products(asset))
    if len(set(comparison_ids)) != len(comparison_ids):
        raise CanonicalReferenceError("optimizer comparison IDs must be globally unique")
    _unsigned(asset.exact_update_count, "optimizer exact update_count", _UINT64_MAXIMUM)
    _validate_routes(asset, master_ids)
