"""Given/When/Then coverage for python_jax JAX RMSNorm forward."""

from __future__ import annotations

from functools import partial
from typing import cast

import jax.numpy as jax_numpy
import numpy as np
import pytest

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    TensorViewClass,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    dtype_conversion,
    rms_norm_forward,
)
from kamerton_jax.kernels.rms_norm import RmsNormForwardArrays, _execute_rms_norm
from kernels.kernel_test_support import (
    assert_bits_unchanged,
    assert_canonical_fp32_rocm_outputs,
    assert_distinct_buffers,
    assert_repeated_exact_outputs,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    nonidentity_vector_view,
    refusal_keeping_inputs,
    refusals_with_each_role_replaced,
    rocm_view,
    snapshot_bits,
)


class WhenRmsNormForwardNumericalOutputsAreNamed:
    def should_retain_exact_stores_when_native_jit_returns_the_named_pytree(self) -> None:
        # Given: zero residuals and positive epsilon with an exact closed-form result.
        residual_stream = np.zeros((1, 2), dtype=np.float32)
        normalization_scale = np.array([3.0, 4.0], dtype=np.float32)
        # When: the unchanged JAX-native arithmetic executes on the selected CPU test route.
        result = _execute_rms_norm(
            jax_numpy.asarray(residual_stream),
            jax_numpy.asarray(normalization_scale),
            jax_numpy.asarray(1.0, dtype=jax_numpy.float32),
        )
        # Then: named leaves retain exact values and the original tuple ordering.
        assert type(result) is RmsNormForwardArrays
        np.testing.assert_array_equal(result.normalized, residual_stream)
        np.testing.assert_array_equal(result.mean_square, np.zeros(1, dtype=np.float32))
        np.testing.assert_array_equal(result.inverse_root_mean_square, np.ones(1, dtype=np.float32))
        assert bool(result.finite)
        assert result.normalized is result[0] and result.finite is result[3]


class WhenRmsNormForwardInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_each_operand_has_the_wrong_rank(self) -> None:
        # Given: valid matrix/vector inputs and one wrong-rank substitute for each role
        matrix = host_view(np.ones((1, 2), dtype=np.float32))
        vector = host_view(np.ones(2, dtype=np.float32))

        # When: each malformed tensor reaches its declared rank boundary
        errors = refusals_with_each_role_replaced(
            rms_norm_forward, (matrix, vector, 1.0e-6), (vector, matrix)
        )

        # Then: both roles return the stable rank refusal before execution
        assert all(error.code is KernelErrorCode.RANK_MISMATCH for error in errors)

    def should_refuse_dimension_mismatch_when_scale_width_differs(self) -> None:
        # Given: rank-correct residual and scale operands with unequal model widths
        residual_stream = host_view(np.ones((2, 3), dtype=np.float32))
        normalization_scale = host_view(np.ones(2, dtype=np.float32))

        # When: RMSNorm validates the cross-role width relation
        error = capture_kernel_error(
            lambda: rms_norm_forward(residual_stream, normalization_scale, 1.0e-6)
        )

        # Then: the mismatch is typed before any device operation
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH

    @pytest.mark.parametrize(
        "rms_epsilon",
        (
            pytest.param(True, id="boolean"),
            pytest.param("1e-6", id="text"),
            pytest.param(0.0, id="zero"),
            pytest.param(-1.0e-6, id="negative"),
            pytest.param(float("inf"), id="infinite"),
            pytest.param(float("nan"), id="not-a-number"),
            pytest.param(5.0e-324, id="rounds-to-zero"),
            pytest.param(1.0e300, id="overflows-fp32"),
        ),
    )
    def should_refuse_invalid_epsilon_when_fp32_binding_is_impossible(
        self,
        rms_epsilon: object,
    ) -> None:
        # Given: valid operands and one scalar outside the positive finite fp32 domain
        residual_stream = host_view(np.ones((1, 1), dtype=np.float32))
        normalization_scale = host_view(np.ones(1, dtype=np.float32))

        # When: the scalar reaches the direct fp32 route boundary
        error = capture_kernel_error(
            lambda: rms_norm_forward(
                residual_stream,
                normalization_scale,
                cast(float, rms_epsilon),
            )
        )

        # Then: no zero, overflow, nonfinite, or nonnumeric substitution is admitted
        assert error.code is KernelErrorCode.INVALID_EPSILON
        assert str(error) == (
            "rms_norm_forward epsilon must be finite, positive, and representable in fp32"
        )

    def should_refuse_non_fp32_when_each_role_has_no_native_route(self) -> None:
        # Given: compatible fp32 and fp16 operands for each tensor role
        matrix = host_view(np.ones((1, 2), dtype=np.float32))
        vector = host_view(np.ones(2, dtype=np.float32))
        fp16_matrix = host_view(np.ones((1, 2), dtype=np.float16))
        fp16_vector = host_view(np.ones(2, dtype=np.float16))

        # When: fp16 occupies each direct RMSNorm role
        errors = refusals_with_each_role_replaced(
            rms_norm_forward, (matrix, vector, 1.0e-6), (fp16_matrix, fp16_vector)
        )

        # Then: neither role is silently widened to fp32
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_nonidentity_views_when_each_role_cannot_materialize(self) -> None:
        # Given: nonidentity admitted matrix/vector views and compatible direct peers
        matrix = host_view(np.ones((2, 2), dtype=np.float32))
        vector = host_view(np.ones(2, dtype=np.float32))
        transformed_matrix = nonidentity_matrix_view(matrix)
        transformed_vector = nonidentity_vector_view(vector)

        # When: each unsupported view occupies its public tensor role
        errors = refusals_with_each_role_replaced(
            rms_norm_forward, (matrix, vector, 1.0e-6), (transformed_matrix, transformed_vector)
        )

        # Then: neither role triggers hidden packing or transformation
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_cpu_when_no_rocm_rms_norm_route_is_present(self) -> None:
        # Given: otherwise valid canonical fp32 operands on the JAX CPU backend
        residual_stream = host_view(np.ones((1, 2), dtype=np.float32))
        normalization_scale = host_view(np.ones(2, dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(
            lambda: rms_norm_forward(residual_stream, normalization_scale, 1.0e-6)
        )

        # Then: host arithmetic does not substitute for the ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenRmsNormForwardExecutesOnRocm:
    def should_publish_normalized_values_and_retained_statistics_in_fresh_storage(self) -> None:
        # Given: two rows whose mean-square plus epsilon has exact square root four
        residual_stream = rocm_view(np.asarray([[3.0, 4.0], [3.0, 4.0]], dtype=np.float32))
        normalization_scale = rocm_view(np.asarray([2.0, 0.5], dtype=np.float32))
        sources = (residual_stream, normalization_scale)
        source_bits = snapshot_bits(sources)

        # When: two normalizations run while every source and result allocation remains live
        first = rms_norm_forward(residual_stream, normalization_scale, 3.5)
        second = rms_norm_forward(residual_stream, normalization_scale, 3.5)
        first_outputs = (
            first.normalized,
            first.mean_square,
            first.inverse_root_mean_square,
        )
        second_outputs = (
            second.normalized,
            second.mean_square,
            second.inverse_root_mean_square,
        )

        # Then: exact equations, repeatability, descriptors, and ownership remain explicit
        expected = (
            [[1.5, 0.5], [1.5, 0.5]],
            [12.5, 12.5],
            [0.25, 0.25],
        )
        assert_repeated_exact_outputs(first_outputs, second_outputs, expected)
        assert_bits_unchanged(sources, source_bits)
        assert_distinct_buffers((*sources, *first_outputs, *second_outputs))
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.residual_stream_view_class is (
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        )
        assert first.normalization_scale_view_class is (
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        )
        assert first.normalized.descriptor.shape_dimensions == (2, 2)
        assert first.mean_square.descriptor.shape_dimensions == (2,)
        assert first.inverse_root_mean_square.descriptor.shape_dimensions == (2,)
        assert first.normalized.descriptor.strides_elements == (2, 1)
        assert first.mean_square.descriptor.strides_elements == (1,)
        assert first.inverse_root_mean_square.descriptor.strides_elements == (1,)
        assert tuple(output.descriptor.storage_extent_elements for output in first_outputs) == (
            4,
            2,
            2,
        )
        assert_canonical_fp32_rocm_outputs(first_outputs)

    def should_refuse_bfloat16_when_each_role_has_no_native_rms_norm_route(self) -> None:
        # Given: compatible fp32 operands and bf16 substitutes for each role
        matrix = rocm_view(np.ones((1, 2), dtype=np.float32))
        vector = rocm_view(np.ones(2, dtype=np.float32))
        bf16_matrix = dtype_conversion(matrix, ElementDataType.BF16).result
        bf16_vector = dtype_conversion(vector, ElementDataType.BF16).result

        # When: bf16 occupies each current RMSNorm tensor role
        errors = refusals_with_each_role_replaced(
            rms_norm_forward, (matrix, vector, 1.0e-6), (bf16_matrix, bf16_vector)
        )

        # Then: neither operand is silently widened into the fp32 route
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_fail_atomically_when_inputs_or_private_statistics_are_nonfinite(self) -> None:
        # Given: nonfinite source roles and finite values that overflow square or root arithmetic
        maximum = np.finfo(np.float32).max
        cases = (
            (np.asarray([[np.inf]], np.float32), np.asarray([1.0], np.float32), 1.0e-6),
            (np.asarray([[1.0]], np.float32), np.asarray([np.nan], np.float32), 1.0e-6),
            (np.asarray([[1.0e20]], np.float32), np.asarray([1.0], np.float32), 1.0e-6),
            (np.asarray([[1.5e19]], np.float32), np.asarray([1.0], np.float32), 2.0e38),
            (np.asarray([[maximum]], np.float32), np.asarray([2.0], np.float32), 1.0e-6),
        )

        # When: each private device tuple reaches its aggregate finite publication predicate
        errors: list[KernelError] = []
        for residual_values, scale_values, epsilon in cases:
            inputs = (rocm_view(residual_values), rocm_view(scale_values))
            errors.append(
                refusal_keeping_inputs(partial(rms_norm_forward, *inputs, epsilon), inputs)
            )

        # Then: no output publishes, borrowed inputs survive, and a finite retry succeeds
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        retry = rms_norm_forward(
            rocm_view(np.asarray([[3.0, 4.0]], dtype=np.float32)),
            rocm_view(np.asarray([2.0, 0.5], dtype=np.float32)),
            3.5,
        )
        assert np.asarray(jax_backend.copy_to_host(retry.normalized)).tolist() == [[1.5, 0.5]]
