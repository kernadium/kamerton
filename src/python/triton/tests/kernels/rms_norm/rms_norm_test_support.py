"""Canonical comparison and shape-derived fp32 envelopes for RMSNorm tests."""

from __future__ import annotations

import math

import numpy as np
import torch
from kamerton_canonical.data_type import immutable_float_tensor
from kamerton_canonical.kernels.graph_elementary import RmsCache, rms_norm, rms_norm_backward
from kamerton_canonical.kernels.operators import NumericContext, RmsTraceRoute
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]


def canonical_forward(
    residual_values: list[list[float]],
    scale_values: list[float],
    epsilon: float,
) -> tuple[Float32Array, Float64Array, Float64Array, RmsCache]:
    """Evaluate the pinned canonical fp32-store RMSNorm forward equation."""

    residual = immutable_float_tensor(np.asarray(residual_values, dtype=np.float32))
    scale = immutable_float_tensor(np.asarray(scale_values, dtype=np.float32))
    normalized, cache = rms_norm(
        residual,
        scale,
        epsilon,
        context=NumericContext("fp32", None),
        route=RmsTraceRoute("test.rms_norm"),
    )
    mean_square = np.mean(residual.astype(np.float64) ** 2, axis=1, dtype=np.float64)
    assert cache is not None
    return normalized, mean_square, cache.inverse_root_mean_square, cache


def canonical_backward(
    gradient_values: list[list[float]],
    cache: RmsCache,
) -> tuple[Float32Array, Float32Array]:
    """Evaluate the pinned canonical fp32-store RMSNorm backward equation."""

    gradient = immutable_float_tensor(np.asarray(gradient_values, dtype=np.float32))
    input_gradient, scale_gradient = rms_norm_backward(
        gradient,
        cache,
        NumericContext("fp32", None),
        "test.rms_norm_backward",
    )
    return input_gradient, scale_gradient


def assert_within_fp32_engine_envelope(
    actual: torch.Tensor,
    canonical: Float32Array | Float64Array,
    reduction_extent: int,
) -> None:
    """Apply a conservative test-only normwise envelope derived from fp32 route depth."""

    observed = actual.detach().cpu().to(torch.float64)
    # Canonical arrays are deliberately immutable; give Torch a writable owned interop copy.
    expected = torch.from_numpy(np.array(canonical, dtype=np.float64, copy=True))
    error_norm = torch.linalg.vector_norm(observed - expected).item()
    reference_norm = torch.linalg.vector_norm(expected).item()
    coordinate_floor = math.sqrt(expected.numel())
    # Provenance derived: NUMERICS-001 allows a fixed engine tree but judges it against canonical
    # f64. Four fp32 stages times its two-sided order-divergence factor give this unit-test
    # envelope; changing it changes only this check, not a TOL-001 asset or benchmark claim.
    route_factor = 8.0
    limit = (
        route_factor
        * max(1, reduction_extent)
        * torch.finfo(torch.float32).eps
        * max(reference_norm, coordinate_floor)
    )
    assert error_norm <= limit, (error_norm, limit)
