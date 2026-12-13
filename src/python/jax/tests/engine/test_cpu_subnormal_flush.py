"""Live XLA CPU subnormal FTZ/DAZ and copy/conversion preservation probes for python_jax."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from engine.test_subnormal_routes import (
    _live_forward_projection,
    _live_jax_grad_input_gradient,
    _live_jax_grad_weight_gradient,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.execution_device import CPU_DEVICE, select_execution_device
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform
from kamerton_jax.kernels import dtype_conversion
from kamerton_jax.kernels.matrix import _BFLOAT16_GEMM_TILE_EXTENT, _matrix_product
from kamerton_jax.optimizer.device_program.programs import flushes_subnormal_floats

_EXTENT = _BFLOAT16_GEMM_TILE_EXTENT

# (left, right, a+0, a+a, a-0, a*b, a/b, a==0, 1x1 dot, 16x16 matmul diagonal)
_FP32_CPU_STIMULI = (
    (0x00000001, 0x3F800000, 0x0, 0x0, 0x0, 0x0, 0x0, True, 0x0, 0x0),
    (
        0x80000001,
        0x3F800000,
        0x0,
        0x80000000,
        0x80000000,
        0x80000000,
        0x80000000,
        True,
        0x80000000,
        0x0,
    ),
    (0x00800000, 0x3F000000, 0x00800000, 0x01000000, 0x00800000, 0x0, 0x01000000, False, 0x0, 0x0),
    (
        0x00800000,
        0x3F800000,
        0x00800000,
        0x01000000,
        0x00800000,
        0x00800000,
        0x00800000,
        False,
        0x00800000,
        0x00800000,
    ),
)

# (left, right, a+0, a+a, a-0, a*b, a/b, a==0)
_BF16_CPU_STIMULI = (
    (0x0001, 0x3F80, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, True),
    (0x8001, 0x3F80, 0x0000, 0x8000, 0x8000, 0x8000, 0x8000, True),
    (0x0080, 0x3F00, 0x0080, 0x0100, 0x0080, 0x0000, 0x0100, False),
    (0x0080, 0x3F80, 0x0080, 0x0100, 0x0080, 0x0080, 0x0080, False),
)

_BF16_MATRIX_CASES = (
    (0x0001, 0x3F80, 0x0000),
    (0x8001, 0x3F80, 0x0000),
    (0x0080, 0x3F00, 0x0000),
    (0x0080, 0x3F80, 0x0080),
)


def _fp32_scalar(word: int, device: jax.Device) -> jax.Array:
    return cast(jax.Array, jax.device_put(np.array(word, dtype=np.uint32).view(np.float32), device))


def _bf16_scalar(word: int, device: jax.Device) -> jax.Array:
    return cast(
        jax.Array, jax.device_put(np.array(word, dtype=np.uint16).view(jnp.bfloat16), device)
    )


def _u32_word(value: jax.Array) -> int:
    return int(np.asarray(value).view(np.uint32).ravel()[0])


def _u16_word(value: jax.Array) -> int:
    return int(np.asarray(value).view(np.uint16).ravel()[0])


def _diagonal_matrix(word: int, *, use_bf16: bool, device: jax.Device) -> jax.Array:
    if use_bf16:
        words16 = np.zeros((_EXTENT, _EXTENT), dtype=np.uint16)
        np.fill_diagonal(words16, word)
        return cast(jax.Array, jax.device_put(words16.view(jnp.bfloat16), device))
    words32 = np.zeros((_EXTENT, _EXTENT), dtype=np.uint32)
    np.fill_diagonal(words32, word)
    return cast(jax.Array, jax.device_put(words32.view(np.float32), device))


def _compiled_fp32_ops(
    left: jax.Array, right: jax.Array, zero: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        left,
        left + zero,
        left + left,
        left - zero,
        left * right,
        left / right,
        left == zero,
        jnp.dot(left.reshape(1, 1), right.reshape(1, 1), precision=jax.lax.Precision.HIGHEST),
    )


def _compiled_bf16_ops(
    left: jax.Array, right: jax.Array, zero: jax.Array, source_fp32: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        left,
        source_fp32.astype(jnp.bfloat16),
        left + zero,
        left + left,
        left - zero,
        left * right,
        left / right,
        left == zero,
    )


class WhenJaxCpuExecutesSubnormalArithmetic:
    def should_flush_fp32_arithmetic_and_preserve_copy_when_xla_cpu_runs(self) -> None:
        # Given: the JAX CPU route declaring subnormal flushing and signed FP32 stimuli.
        assert flushes_subnormal_floats("cpu") is True
        select_execution_device(CPU_DEVICE)
        device = jax.devices("cpu")[0]
        zero = _fp32_scalar(0x00000000, device)
        execute_ops = jax.jit(_compiled_fp32_ops)
        execute_matmul = jax.jit(_matrix_product)

        # When: compiled FP32 copy, arithmetic, compare-to-zero, and 16x16 matmul run on CPU.
        observed: list[
            tuple[tuple[int, int, int, int, int, int, bool, int], npt.NDArray[np.uint32]]
        ] = []
        for lw, rw, *_expected in _FP32_CPU_STIMULI:
            copied, add_z, add_self, sub_z, mul, div, eq_zero, dot1 = execute_ops(
                _fp32_scalar(lw, device), _fp32_scalar(rw, device), zero
            )
            prod, finite = execute_matmul(
                _diagonal_matrix(lw, use_bf16=False, device=device),
                _diagonal_matrix(rw, use_bf16=False, device=device),
            )
            assert bool(jax.device_get(finite))
            scalars = (
                _u32_word(copied),
                _u32_word(add_z),
                _u32_word(add_self),
                _u32_word(sub_z),
                _u32_word(mul),
                _u32_word(div),
                bool(jax.device_get(eq_zero)),
                _u32_word(dot1),
            )
            observed.append((scalars, np.asarray(prod).view(np.uint32)))

        # Then: copies preserve signed subnormal bits while compiled FP32 arithmetic exhibits
        # FTZ/DAZ and preserves smallest normal times one.
        for (lw, _rw, az, aa, sz, mul_w, div_w, eq0, dot1_w, mat_diag), (scalars, mat) in zip(
            _FP32_CPU_STIMULI, observed, strict=True
        ):
            assert scalars == (lw, az, aa, sz, mul_w, div_w, eq0, dot1_w)
            expected_mat = np.zeros((_EXTENT, _EXTENT), dtype=np.uint32)
            np.fill_diagonal(expected_mat, mat_diag)
            np.testing.assert_array_equal(mat, expected_mat)

    def should_flush_bf16_arithmetic_and_preserve_conversion_when_xla_cpu_runs(self) -> None:
        # Given: the JAX CPU route and signed BF16 subnormal plus min-normal stimuli.
        select_execution_device(CPU_DEVICE)
        device = jax.devices("cpu")[0]
        zero = _bf16_scalar(0x0000, device)
        execute_ops = jax.jit(_compiled_bf16_ops)

        # When: compiled BF16 copy, conversion, arithmetic, compare-to-zero, and production
        # dtype_conversion run on XLA CPU.
        observed: list[tuple[int, int, int, int, int, int, int, int, bool]] = []
        for lw, rw, *_expected in _BF16_CPU_STIMULI:
            copied, cast_bf16, add_z, add_self, sub_z, mul, div, eq_zero = execute_ops(
                _bf16_scalar(lw, device),
                _bf16_scalar(rw, device),
                zero,
                _fp32_scalar(lw << 16, device),
            )
            admitted = jax_backend.admit_array(
                jax.device_put(np.array([[lw << 16]], dtype=np.uint32).view(np.float32), device),
                NormalizedLayoutTransform.identity(2),
            )
            converted = dtype_conversion(admitted, ElementDataType.BF16).result
            conv_w = int(np.asarray(jax_backend.copy_to_host(converted)).view(np.uint16)[0, 0])
            observed.append(
                (
                    _u16_word(copied),
                    _u16_word(cast_bf16),
                    conv_w,
                    _u16_word(add_z),
                    _u16_word(add_self),
                    _u16_word(sub_z),
                    _u16_word(mul),
                    _u16_word(div),
                    bool(jax.device_get(eq_zero)),
                )
            )

        # Then: copy and FP32->BF16 conversions preserve signed subnormal bits while compiled
        # BF16 arithmetic flushes subnormals and treats them as zero in comparisons.
        for (lw, _rw, az, aa, sz, mul_w, div_w, eq0), actual in zip(
            _BF16_CPU_STIMULI, observed, strict=True
        ):
            assert actual == (lw, lw, lw, az, aa, sz, mul_w, div_w, eq0)

    @pytest.mark.parametrize(
        ("operation", "result_dtype"),
        (
            pytest.param(_live_forward_projection, "bf16", id="forward-projection"),
            pytest.param(_live_jax_grad_input_gradient, "bf16", id="jax-grad-input-gradient"),
            pytest.param(_live_jax_grad_weight_gradient, "fp32", id="jax-grad-weight-gradient"),
        ),
    )
    def should_flush_production_bf16_matrix_ops_to_positive_zero_on_cpu(
        self,
        operation: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
        result_dtype: Literal["bf16", "fp32"],
    ) -> None:
        # Given: one production 16x16 BF16 graph matrix route executing on XLA CPU.
        select_execution_device(CPU_DEVICE)
        device = jax.devices("cpu")[0]
        execute = jax.jit(operation)
        word_dtype = np.uint16 if result_dtype == "bf16" else np.uint32

        # When: subnormal and smallest-normal diagonal operands execute on CPU.
        outputs: list[tuple[npt.NDArray[Any], int]] = []
        for lw, rw, expected_bf16 in _BF16_MATRIX_CASES:
            res, finite = execute(
                _diagonal_matrix(lw, use_bf16=True, device=device),
                _diagonal_matrix(rw, use_bf16=True, device=device),
            )
            assert bool(jax.device_get(finite))
            expected_word = expected_bf16 if result_dtype == "bf16" else expected_bf16 << 16
            outputs.append((np.asarray(res).view(word_dtype), expected_word))

        # Then: subnormal cases flush to positive zero while min normal times one survives.
        for actual, expected_word in outputs:
            expected = np.zeros((_EXTENT, _EXTENT), dtype=word_dtype)
            np.fill_diagonal(expected, expected_word)
            np.testing.assert_array_equal(actual, expected)
