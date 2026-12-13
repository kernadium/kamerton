"""Witness-calibrated per-element L_inf bound and subnormal flush-to-zero rule."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, final

import numpy as np
from numpy.typing import NDArray

from ..errors import CanonicalReferenceError

_PROFILE_MARGIN = 1.10
_RELATIVE_FP32_FLOOR = 1.3e-6
_MIN_NORMAL_FP32 = math.ldexp(1.0, -126)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementwiseViolation:
    """Identify a coordinate that fails per-element or subnormal-preservation rules."""

    flat_index: int
    element_index: tuple[int, ...]
    expected: float
    actual: float
    absolute_error: float
    limit: float


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ElementwiseCheckResult:
    """Carry the evaluated L_inf limit, worst coordinate violation, and reason IDs."""

    max_abs_limit: float | None
    violation: ElementwiseViolation | None
    failure_reason_ids: tuple[str, ...]


def _flushed_subnormal_mask(
    golden: NDArray[np.float64], candidate: NDArray[np.float64]
) -> NDArray[np.bool_]:
    magnitude = np.abs(golden)
    return np.asarray((magnitude > 0.0) & (magnitude < _MIN_NORMAL_FP32) & (candidate == 0.0))


def _require_bool(flushes_subnormals: bool) -> None:
    if type(flushes_subnormals) is not bool:
        raise CanonicalReferenceError("subnormal flush declaration must be boolean")


def _replace_masked[ScalarT: np.generic](
    mask: NDArray[np.bool_], golden: NDArray[ScalarT], candidate: NDArray[ScalarT]
) -> NDArray[ScalarT]:
    if not bool(np.any(mask)):
        return candidate
    adjusted = np.where(mask, golden, candidate).astype(candidate.dtype, copy=False)
    adjusted.setflags(write=False)
    return adjusted


def apply_subnormal_flush(
    golden: NDArray[np.float64], candidate: NDArray[np.float64], *, flushes_subnormals: bool
) -> NDArray[np.float64]:
    """Accept exact zero only where the stored reference is subnormal and the route declares FTZ."""
    _require_bool(flushes_subnormals)
    if not flushes_subnormals or not bool(np.isfinite(candidate).all()):
        return candidate
    return _replace_masked(_flushed_subnormal_mask(golden, candidate), golden, candidate)


def apply_bf16_subnormal_flush(
    golden: NDArray[np.uint16], candidate: NDArray[np.uint16], *, flushes_subnormals: bool
) -> NDArray[np.uint16]:
    """Accept BF16 exact zero codes only where the stored reference word is a BF16 subnormal."""
    _require_bool(flushes_subnormals)
    cand_mag = candidate & np.uint16(0x7FFF)
    if not flushes_subnormals or bool(np.any(cand_mag >= np.uint16(0x7F80))):
        return candidate
    gold_mag = golden & np.uint16(0x7FFF)
    flushed = (gold_mag > 0) & (gold_mag < np.uint16(0x0080)) & (cand_mag == 0)
    return _replace_masked(flushed, golden, candidate)


def elementwise_allowance_limit(
    center: NDArray[np.float64], maximum_store_error: float, storage_dtype: Literal["fp32", "bf16"]
) -> float:
    """Derive L_inf = max(1.10 * E_inf, elem_floor) from the 4-witness A/P/F/T sample maximum."""
    if not math.isfinite(maximum_store_error) or maximum_store_error < 0.0:
        raise CanonicalReferenceError("elementwise store spread must be finite and nonnegative")
    max_mag = float(np.max(np.abs(center)))
    if storage_dtype == "fp32":
        floor = _RELATIVE_FP32_FLOOR * max_mag
    elif storage_dtype == "bf16":
        floor = 0.0 if max_mag == 0.0 else math.ldexp(0.5, max(-133, math.frexp(max_mag)[1] - 8))
    else:
        raise CanonicalReferenceError("elementwise storage dtype is unsupported")
    return max(_PROFILE_MARGIN * maximum_store_error, floor)


def _validated_limit(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CanonicalReferenceError("per-element limit must be finite and nonnegative")
    limit = float(value)
    if not math.isfinite(limit) or limit < 0.0:
        raise CanonicalReferenceError("per-element limit must be finite and nonnegative")
    return limit


def _violation_at(
    golden: NDArray[np.float64], candidate: NDArray[np.float64], index: int, limit: float
) -> ElementwiseViolation:
    expected = float(golden.reshape(-1)[index])
    actual = float(candidate.reshape(-1)[index])
    return ElementwiseViolation(
        flat_index=index,
        element_index=tuple(int(axis) for axis in np.unravel_index(index, golden.shape)),
        expected=expected,
        actual=actual,
        absolute_error=abs(actual - expected),
        limit=limit,
    )


def evaluate_elementwise_checks(
    golden: NDArray[np.float64],
    candidate: NDArray[np.float64],
    absolute_error: NDArray[np.float64],
    *,
    max_abs_limit: float | None,
    flushes_subnormals: bool,
) -> ElementwiseCheckResult:
    """Evaluate conjunctive L_inf and fail-closed undeclared-subnormal-flush predicates."""
    _require_bool(flushes_subnormals)
    limit = _validated_limit(max_abs_limit)
    if not bool(np.isfinite(candidate).all()):
        return ElementwiseCheckResult(max_abs_limit=limit, violation=None, failure_reason_ids=())
    limit_hit: ElementwiseViolation | None = None
    if limit is not None:
        worst = int(np.argmax(absolute_error))
        if float(absolute_error.reshape(-1)[worst]) > limit:
            limit_hit = _violation_at(golden, candidate, worst, limit)
    flush_hit: ElementwiseViolation | None = None
    if not flushes_subnormals:
        flushed = _flushed_subnormal_mask(golden, candidate)
        if bool(np.any(flushed)):
            flush_hit = _violation_at(
                golden, candidate, int(np.flatnonzero(flushed.reshape(-1))[0]), 0.0
            )
    reasons = (
        *(("elementwise_limit",) if limit_hit is not None else ()),
        *(("undeclared_subnormal_flush",) if flush_hit is not None else ()),
    )
    return ElementwiseCheckResult(
        max_abs_limit=limit,
        violation=limit_hit or flush_hit,
        failure_reason_ids=reasons,
    )
