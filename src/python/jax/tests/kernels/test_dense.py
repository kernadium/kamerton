"""Given/When/Then coverage for python_jax JAX dense forward."""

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
    dense_forward,
    dtype_conversion,
)
from kernels.kernel_test_support import (
    assert_bits_unchanged,
    assert_canonical_fp32_rocm_output,
    assert_distinct_buffers,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    nonidentity_vector_view,
    refusal_keeping_inputs,
    refusals_with_each_role_replaced,
    rocm_view,
    snapshot_bits,
)


class WhenDenseForwardInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_each_operand_has_the_wrong_rank(self) -> None:
        # Given: valid operands and one wrong-rank substitute for each tensor role
        matrix = host_view(np.ones((2, 2), dtype=np.float32))
        vector = host_view(np.ones(2, dtype=np.float32))
        rank_two_bias = host_view(np.ones((1, 2), dtype=np.float32))

        # When: each role reaches its declared rank boundary
        errors = refusals_with_each_role_replaced(
            dense_forward, (matrix, matrix, vector), (vector, vector, rank_two_bias)
        )

        # Then: all wrong-rank roles return the stable refusal before execution
        assert all(error.code is KernelErrorCode.RANK_MISMATCH for error in errors)

    def should_refuse_dimension_mismatch_when_widths_do_not_agree(self) -> None:
        # Given: one input/weight mismatch and one weight/bias mismatch
        input_tensor = host_view(np.ones((2, 3), dtype=np.float32))
        weight = host_view(np.ones((2, 2), dtype=np.float32))
        narrow_input = host_view(np.ones((2, 2), dtype=np.float32))
        wide_bias = host_view(np.ones(3, dtype=np.float32))
        bias = host_view(np.ones(2, dtype=np.float32))

        # When: each incompatible dimension set is validated
        errors = (
            capture_kernel_error(lambda: dense_forward(input_tensor, weight, bias)),
            capture_kernel_error(lambda: dense_forward(narrow_input, weight, wide_bias)),
        )

        # Then: both mismatches are typed before device selection
        assert all(error.code is KernelErrorCode.DIMENSION_MISMATCH for error in errors)

    def should_refuse_non_fp32_when_each_role_has_no_native_route(self) -> None:
        # Given: compatible fp32 operands and fp16 substitutes for every role
        matrix = host_view(np.ones((2, 2), dtype=np.float32))
        vector = host_view(np.ones(2, dtype=np.float32))
        fp16_matrix = host_view(np.ones((2, 2), dtype=np.float16))
        fp16_vector = host_view(np.ones(2, dtype=np.float16))

        # When: fp16 occupies each dense input role
        errors = refusals_with_each_role_replaced(
            dense_forward, (matrix, matrix, vector), (fp16_matrix, fp16_matrix, fp16_vector)
        )

        # Then: no role is silently widened to fp32
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_nonidentity_views_when_each_role_cannot_materialize(self) -> None:
        # Given: nonidentity rank-two and rank-one views plus direct peers
        transformed_matrix = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        transformed_bias = nonidentity_vector_view(host_view(np.ones(2, dtype=np.float32)))
        matrix = host_view(np.ones((2, 2), dtype=np.float32))
        bias = host_view(np.ones(2, dtype=np.float32))

        # When: each transformed view reaches the direct-layout subset
        errors = refusals_with_each_role_replaced(
            dense_forward,
            (matrix, matrix, bias),
            (transformed_matrix, transformed_matrix, transformed_bias),
        )

        # Then: no role triggers implicit packing or transpose
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_cpu_when_no_rocm_dense_route_is_present(self) -> None:
        # Given: compatible canonical fp32 operands on the JAX CPU backend
        input_tensor = host_view(np.ones((2, 2), dtype=np.float32))
        weight = host_view(np.ones((2, 2), dtype=np.float32))
        bias = host_view(np.ones(2, dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: dense_forward(input_tensor, weight, bias))

        # Then: CPU arithmetic does not substitute for the ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenDenseForwardExecutesOnRocm:
    def should_publish_an_exact_affine_result_in_fresh_storage(self) -> None:
        # Given: canonical fp32 input, [output,input] weight, and bias
        input_tensor = rocm_view(np.arange(1, 7, dtype=np.float32).reshape(2, 3))
        weight = rocm_view(np.asarray([[1.0, -1.0, 2.0], [0.5, 1.0, -0.5]], dtype=np.float32))
        bias = rocm_view(np.asarray([0.25, -1.0], dtype=np.float32))
        sources = (input_tensor, weight, bias)
        source_bits = snapshot_bits(sources)

        # When: two affine projections run while all source and result allocations remain live
        first = dense_forward(input_tensor, weight, bias)
        second = dense_forward(input_tensor, weight, bias)
        first_bits = np.asarray(jax_backend.copy_to_host(first.result)).view(np.uint32)
        second_bits = np.asarray(jax_backend.copy_to_host(second.result)).view(np.uint32)

        # Then: exact stores, descriptors, device identity, and ownership are retained
        expected = np.asarray([[5.25, 0.0], [11.25, 3.0]], dtype=np.float32).view(np.uint32)
        assert first_bits.tolist() == expected.tolist()
        assert second_bits.tolist() == expected.tolist()
        assert_bits_unchanged(sources, source_bits)
        assert_distinct_buffers((*sources, first.result, second.result))
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.input_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.weight_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.bias_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(first.result, (2, 2), (2, 1), 4)

    def should_pin_reduction_store_barrier_and_subnormal_behavior(self) -> None:
        # Given: reduction, contraction, matrix-store/bias-add, and subnormal discriminators
        ordered_input = (
            np.asarray([0xBEDC6873, 0x3D526F1F, 0xBDF55AE6, 0x3EBB25A9], dtype=np.uint32)
            .view(np.float32)
            .reshape(1, 4)
        )
        ordered_weight = (
            np.asarray([0xBF0FD694, 0x41255AB0, 0x3D551283, 0x3F691DF6], dtype=np.uint32)
            .view(np.float32)
            .reshape(1, 4)
        )
        contraction_input = (
            np.asarray([0x3AF2E2AE, 0xC592504E], dtype=np.uint32).view(np.float32).reshape(1, 2)
        )
        contraction_weight = (
            np.asarray([0x4528A85B, 0x3D24D61E], dtype=np.uint32).view(np.float32).reshape(1, 2)
        )
        store_values = np.asarray([0x40AF54F6, 0xBF9C78A0, 0x40E580AF], dtype=np.uint32).view(
            np.float32
        )
        minimum = np.asarray([[0x00800000]], dtype=np.uint32).view(np.float32)
        zero = np.asarray([0.0], dtype=np.float32)

        # When: each discriminator executes through the direct physical route
        ordered = dense_forward(
            rocm_view(ordered_input), rocm_view(ordered_weight), rocm_view(zero)
        ).result
        contracted = dense_forward(
            rocm_view(contraction_input), rocm_view(contraction_weight), rocm_view(zero)
        ).result
        stored = dense_forward(
            rocm_view(store_values[0:1].reshape(1, 1)),
            rocm_view(store_values[1:2].reshape(1, 1)),
            rocm_view(store_values[2:3]),
        ).result
        subnormal = dense_forward(
            rocm_view(minimum),
            rocm_view(np.asarray([[0.5]], dtype=np.float32)),
            rocm_view(zero),
        ).result

        # Then: the repeatable route and explicit matrix-store boundary retain exact code points
        outputs = (ordered, contracted, stored, subnormal)
        bits = [
            int(np.asarray(jax_backend.copy_to_host(output)).view(np.uint32).item())
            for output in outputs
        ]
        assert bits == [0x3F8CBA70, 0xC3376B80, 0x3EF2BE80, 0x00400000]
        assert bits[2] != 0x3EF2BE86

    def should_refuse_bfloat16_when_each_role_has_no_native_dense_route(self) -> None:
        # Given: compatible fp32 operands and bf16 substitutes for every role
        matrix = rocm_view(np.ones((2, 2), dtype=np.float32))
        vector = rocm_view(np.ones(2, dtype=np.float32))
        bf16_matrix = dtype_conversion(matrix, ElementDataType.BF16).result
        bf16_vector = dtype_conversion(vector, ElementDataType.BF16).result

        # When: bf16 occupies each direct dense tensor role
        errors = refusals_with_each_role_replaced(
            dense_forward, (matrix, matrix, vector), (bf16_matrix, bf16_matrix, bf16_vector)
        )

        # Then: no operand is silently widened to the current fp32 route
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_fail_atomically_when_inputs_or_affine_result_are_nonfinite(self) -> None:
        # Given: each nonfinite input role and three finite overflow sites
        one_matrix = np.asarray([[1.0]], dtype=np.float32)
        zero_bias = np.asarray([0.0], dtype=np.float32)
        maximum = np.asarray([[np.finfo(np.float32).max]], dtype=np.float32)
        maximum_bias = np.asarray([np.finfo(np.float32).max], dtype=np.float32)
        cases = (
            (np.asarray([[np.inf]], np.float32), one_matrix, zero_bias),
            (one_matrix, np.asarray([[np.nan]], np.float32), zero_bias),
            (one_matrix, one_matrix, np.asarray([-np.inf], np.float32)),
            (maximum, np.asarray([[2.0]], np.float32), zero_bias),
            (np.full((1, 4), 1.0e19, np.float32), np.full((1, 4), 1.0e19, np.float32), zero_bias),
            (maximum, one_matrix, maximum_bias),
        )

        # When: each device computation reaches its finite publication predicate
        errors: list[KernelError] = []
        for input_values, weight_values, bias_values in cases:
            inputs = tuple(
                rocm_view(values) for values in (input_values, weight_values, bias_values)
            )
            errors.append(refusal_keeping_inputs(partial(dense_forward, *inputs), inputs))

        # Then: every failure is typed before publication and a finite retry succeeds
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        retry = dense_forward(
            rocm_view(np.asarray([[2.0]], dtype=np.float32)),
            rocm_view(np.asarray([[3.0]], dtype=np.float32)),
            rocm_view(np.asarray([4.0], dtype=np.float32)),
        )
        assert np.asarray(jax_backend.copy_to_host(retry.result)).tolist() == [[10.0]]
