"""JAX-native ARCH-001 RMSNorm forward evaluation with retained statistics."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from kamerton_python_shared.data_type.storage import require_positive_binary32_parameter

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)

from ._direct_route import (
    DirectExecutionResult,
    reauthenticate_input,
    require_direct_route,
    require_fresh_kernel_outputs,
)
from ._finiteness import _all_finite, _reduce_all, _row_finite
from .errors import KernelError, KernelErrorCode

_RESIDUAL_RANK = 2
_SCALE_RANK = 1


@dataclass(frozen=True, slots=True)
class RmsNormForwardResult(DirectExecutionResult):
    """One normalized activation and the two fresh statistics needed by backward."""

    normalized: TensorView
    mean_square: TensorView
    inverse_root_mean_square: TensorView
    residual_stream_view_class: TensorViewClass
    normalization_scale_view_class: TensorViewClass


class RmsNormForwardArrays(NamedTuple):
    """Named native pytree leaves; the existing JIT output order is unchanged."""

    normalized: jax.Array
    mean_square: jax.Array
    inverse_root_mean_square: jax.Array
    finite: jax.Array


def _rms_norm(
    residual_stream: jax.Array,
    normalization_scale: jax.Array,
    rms_epsilon: jax.Array,
    *,
    parameters_prevalidated: bool = False,
) -> RmsNormForwardArrays:
    # GRAPH-001 RMSNorm: mean_square = sum(residual_stream**2) / model_width;
    # normalized = residual_stream * normalization_scale / sqrt(mean_square + rms_epsilon).
    # Keep the explicit operation order and retained statistic stores, not a fused rewrite.
    square_terms = residual_stream * residual_stream
    square_sum = jnp.sum(square_terms, axis=1, dtype=jnp.float32)
    model_width = jnp.asarray(residual_stream.shape[1], dtype=jnp.float32)
    mean_square = square_sum / model_width
    root_argument = mean_square + rms_epsilon
    root_mean_square = jnp.sqrt(root_argument)
    inverse_root_mean_square = jnp.float32(1.0) / root_mean_square
    normalized = residual_stream * inverse_root_mean_square[:, None]
    normalized = normalized * normalization_scale[None, :]
    row_finite = (
        _row_finite(residual_stream, square_terms, normalized)
        & jnp.isfinite(square_sum)
        & jnp.isfinite(mean_square)
        & jnp.isfinite(root_argument)
        & jnp.isfinite(root_mean_square)
        & jnp.isfinite(inverse_root_mean_square)
    )
    finite = _reduce_all(row_finite) & (
        jnp.asarray(True) if parameters_prevalidated else _all_finite(normalization_scale)
    )
    return RmsNormForwardArrays(
        normalized=normalized,
        mean_square=mean_square,
        inverse_root_mean_square=inverse_root_mean_square,
        finite=finite,
    )


_execute_rms_norm = compile_program(_rms_norm)


def rms_norm_forward(
    residual_stream: TensorView,
    normalization_scale: TensorView,
    rms_epsilon: float,
) -> RmsNormForwardResult:
    """Normalize one authenticated fp32 residual stream and retain fresh statistics."""

    compute_epsilon = _require_input_contract(
        residual_stream,
        normalization_scale,
        rms_epsilon,
    )
    residual_array = jax_backend.logical_array(residual_stream)
    scale_array = jax_backend.logical_array(normalization_scale)
    try:
        arrays = _execute_rms_norm(
            residual_array,
            scale_array,
            jnp.asarray(compute_epsilon, dtype=jnp.float32),
        )
        arrays.normalized.block_until_ready()
        arrays.mean_square.block_until_ready()
        arrays.inverse_root_mean_square.block_until_ready()
        if not bool(jax.device_get(arrays.finite)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "rms_norm_forward encountered a nonfinite input, statistic, or result",
            )
        normalized = jax_backend.admit_array(
            arrays.normalized,
            NormalizedLayoutTransform.identity(_RESIDUAL_RANK),
        )
        mean_square = jax_backend.admit_array(
            arrays.mean_square,
            NormalizedLayoutTransform.identity(_SCALE_RANK),
        )
        inverse_root_mean_square = jax_backend.admit_array(
            arrays.inverse_root_mean_square,
            NormalizedLayoutTransform.identity(_SCALE_RANK),
        )
        outputs = (normalized, mean_square, inverse_root_mean_square)
        batch_size = residual_stream.descriptor.shape_dimensions[0]
        require_fresh_kernel_outputs(
            (residual_stream, normalization_scale),
            outputs,
            expected_shapes=(
                residual_stream.descriptor.shape_dimensions,
                (batch_size,),
                (batch_size,),
            ),
            expected_dtype=ElementDataType.FP32,
            message="rms_norm_forward must publish three fresh mutually nonaliasing fp32 outputs",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX rms_norm_forward execution failed: {error}",
        ) from error
    return RmsNormForwardResult(
        normalized=normalized,
        mean_square=mean_square,
        inverse_root_mean_square=inverse_root_mean_square,
        residual_stream_view_class=residual_stream.view_class,
        normalization_scale_view_class=normalization_scale.view_class,
    )


def _require_input_contract(
    residual_stream: TensorView,
    normalization_scale: TensorView,
    rms_epsilon: object,
) -> float:
    for view, role in (
        (residual_stream, "residual_stream"),
        (normalization_scale, "normalization_scale"),
    ):
        reauthenticate_input(view, role)
    if residual_stream.descriptor.rank != _RESIDUAL_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "rms_norm_forward residual_stream must have rank two",
        )
    if normalization_scale.descriptor.rank != _SCALE_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "rms_norm_forward normalization_scale must have rank one",
        )
    model_width = residual_stream.descriptor.shape_dimensions[1]
    if normalization_scale.descriptor.shape_dimensions != (model_width,):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "rms_norm_forward normalization scale width must equal the residual width",
        )
    compute_epsilon = _require_compute_epsilon(rms_epsilon)
    _require_direct_route((residual_stream, normalization_scale))
    return compute_epsilon


def _require_compute_epsilon(value: object) -> float:
    return require_positive_binary32_parameter(
        value,
        partial(
            KernelError,
            KernelErrorCode.INVALID_EPSILON,
            "rms_norm_forward epsilon must be finite, positive, and representable in fp32",
        ),
    )


def _require_direct_route(views: tuple[TensorView, ...]) -> None:
    require_direct_route(views, "RMSNorm", "operands")
