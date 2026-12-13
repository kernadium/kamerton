"""Given/When/Then coverage for python_jax JAX mean-squared-error forward."""

from __future__ import annotations

from functools import partial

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
    mean_squared_error_forward,
)
from kernels.kernel_test_support import (
    assert_bits_unchanged,
    assert_canonical_fp32_rocm_output,
    assert_distinct_buffers,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    refusal_keeping_inputs,
    refusals_with_each_role_replaced,
    rocm_view,
    snapshot_bits,
)


class WhenMeanSquaredErrorForwardInputContractIsInvalid:
    def should_refuse_shape_mismatch_when_operand_extents_differ(self) -> None:
        # Given: canonical fp32 operands with distinct logical shapes
        prediction = host_view(np.ones((1, 2), dtype=np.float32))
        target = host_view(np.ones(2, dtype=np.float32))

        # When: the pair reaches the closed same-shape boundary
        error = capture_kernel_error(lambda: mean_squared_error_forward(prediction, target))

        # Then: the mismatch is typed before device execution
        assert error.code is KernelErrorCode.SHAPE_MISMATCH

    def should_refuse_rank_zero_when_shape_has_no_axis(self) -> None:
        # Given: two authenticated fp32 scalar views
        prediction = host_view(np.asarray(1.0, dtype=np.float32))
        target = host_view(np.asarray(0.0, dtype=np.float32))

        # When: scalars reach the required nonempty-shape boundary
        error = capture_kernel_error(lambda: mean_squared_error_forward(prediction, target))

        # Then: rank-zero input cannot masquerade as a nonempty tensor shape
        assert error.code is KernelErrorCode.EMPTY_SHAPE

    def should_refuse_non_fp32_when_each_role_has_no_direct_route(self) -> None:
        # Given: one compatible fp32 pair and fp16 substitutes for each role
        fp32 = host_view(np.ones(2, dtype=np.float32))
        fp16 = host_view(np.ones(2, dtype=np.float16))

        # When: fp16 occupies each public operand role
        errors = refusals_with_each_role_replaced(
            mean_squared_error_forward, (fp32, fp32), (fp16, fp16)
        )

        # Then: neither role is silently widened to fp32
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_nonidentity_views_when_each_role_cannot_materialize(self) -> None:
        # Given: a valid allocation with a nonidentity logical transform
        transformed = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        direct = host_view(np.ones((2, 2), dtype=np.float32))

        # When: the transformed view occupies each operand role
        errors = refusals_with_each_role_replaced(
            mean_squared_error_forward, (direct, direct), (transformed, transformed)
        )

        # Then: no hidden packing or transpose satisfies either role
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_cpu_when_no_rocm_loss_route_is_present(self) -> None:
        # Given: otherwise valid canonical fp32 operands on the JAX CPU backend
        prediction = host_view(np.asarray([1.0], dtype=np.float32))
        target = host_view(np.asarray([0.0], dtype=np.float32))

        # When: evaluation reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: mean_squared_error_forward(prediction, target))

        # Then: host arithmetic does not substitute for the ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenMeanSquaredErrorForwardExecutesOnRocm:
    def should_publish_the_element_mean_as_one_fresh_scalar(self) -> None:
        # Given: six prediction errors whose element mean differs from their sum and batch mean
        prediction = rocm_view(np.asarray([[1.0, -2.0, 3.0], [4.0, -5.0, 6.0]], np.float32))
        target = rocm_view(np.asarray([[0.0, -1.0, 1.0], [1.0, -1.0, 1.0]], np.float32))
        sources = (prediction, target)
        source_bits = snapshot_bits(sources)

        # When: two reductions execute while all input and output allocations remain live
        first = mean_squared_error_forward(prediction, target)
        second = mean_squared_error_forward(prediction, target)
        first_bits = np.asarray(jax_backend.copy_to_host(first.loss)).view(np.uint32)
        second_bits = np.asarray(jax_backend.copy_to_host(second.loss)).view(np.uint32)

        # Then: the B*O mean, local-route repeatability, descriptor, and ownership are explicit
        assert first_bits.item() == 0x41155556
        assert second_bits.item() == first_bits.item()
        assert_bits_unchanged(sources, source_bits)
        assert_distinct_buffers((*sources, first.loss, second.loss))
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.prediction_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.target_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(first.loss, (), (), 1)

    def should_execute_rank_eight_and_preserve_a_zero_loss(self) -> None:
        # Given: equal rank-eight tensors at the admitted rank boundary
        values = np.asarray([1.0, -2.0], dtype=np.float32).reshape((1, 1, 1, 1, 1, 1, 1, 2))
        prediction = rocm_view(values)
        target = rocm_view(values.copy())

        # When: loss reduces the complete generic shape
        outcome = mean_squared_error_forward(prediction, target)

        # Then: the exact finite zero is stored in a rank-zero result
        bits = np.asarray(jax_backend.copy_to_host(outcome.loss)).view(np.uint32)
        assert bits.item() == 0x00000000

    def should_refuse_bfloat16_when_each_role_has_no_native_loss_route(self) -> None:
        # Given: a direct fp32 operand and an authenticated bf16 conversion
        fp32 = rocm_view(np.ones(2, dtype=np.float32))
        bf16 = dtype_conversion(fp32, ElementDataType.BF16).result

        # When: bf16 occupies each current loss operand role
        errors = refusals_with_each_role_replaced(
            mean_squared_error_forward, (fp32, fp32), (bf16, bf16)
        )

        # Then: neither input is silently widened into the fp32 route
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_fail_atomically_when_inputs_or_private_reduction_are_nonfinite(self) -> None:
        # Given: nonfinite operands plus finite difference, square, and reduction overflow cases
        maximum = np.finfo(np.float32).max
        cases = (
            (np.asarray([np.inf], np.float32), np.asarray([0.0], np.float32)),
            (np.asarray([0.0], np.float32), np.asarray([np.nan], np.float32)),
            (np.asarray([maximum], np.float32), np.asarray([-maximum], np.float32)),
            (np.asarray([1.0e20], np.float32), np.asarray([0.0], np.float32)),
            (np.full(4, 1.0e19, np.float32), np.zeros(4, np.float32)),
        )

        # When: each private device result reaches its finite publication predicate
        errors: list[KernelError] = []
        for prediction_values, target_values in cases:
            inputs = (rocm_view(prediction_values), rocm_view(target_values))
            errors.append(
                refusal_keeping_inputs(partial(mean_squared_error_forward, *inputs), inputs)
            )

        # Then: no loss publishes, borrowed inputs survive, and a finite retry succeeds
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        retry = mean_squared_error_forward(
            rocm_view(np.asarray([3.0], dtype=np.float32)),
            rocm_view(np.asarray([1.0], dtype=np.float32)),
        )
        assert np.asarray(jax_backend.copy_to_host(retry.loss)).item() == 4.0
