"""Given/When/Then coverage for python_jax JAX SwiGLU forward."""

from __future__ import annotations

import math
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
    swiglu_forward,
)
from kernels.kernel_test_support import (
    assert_canonical_fp32_rocm_output,
    assert_distinct_buffers,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    refusal_keeping_inputs,
    refusals_with_each_role_replaced,
    rocm_view,
)


class WhenSwiGluForwardInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_either_operand_is_not_a_matrix(self) -> None:
        # Given: one rank-one and one rank-two canonical fp32 view in each tensor role
        vector = host_view(np.ones(2, dtype=np.float32))
        matrix = host_view(np.ones((1, 2), dtype=np.float32))

        # When: each invalid role reaches the shared rank boundary
        errors = refusals_with_each_role_replaced(
            swiglu_forward, (matrix, matrix), (vector, vector)
        )

        # Then: both roles return the same stable rank refusal before execution
        assert all(error.code is KernelErrorCode.RANK_MISMATCH for error in errors)

    def should_refuse_dimension_mismatch_when_matrix_shapes_differ(self) -> None:
        # Given: two rank-two fp32 views with distinct intermediate dimensions
        up_projection = host_view(np.ones((2, 2), dtype=np.float32))
        gate_projection = host_view(np.ones((2, 1), dtype=np.float32))

        # When: SwiGLU validates complete shape identity
        error = capture_kernel_error(lambda: swiglu_forward(up_projection, gate_projection))

        # Then: equal-rank incompatible dimensions are reported explicitly
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH

    def should_refuse_non_fp32_when_either_role_has_no_native_route(self) -> None:
        # Given: compatible fp32 and fp16 matrices assigned to both tensor roles
        fp32 = host_view(np.ones((1, 2), dtype=np.float32))
        fp16 = host_view(np.ones((1, 2), dtype=np.float16))

        # When: each fp16 role reaches direct-route selection
        errors = refusals_with_each_role_replaced(swiglu_forward, (fp32, fp32), (fp16, fp16))

        # Then: neither role is silently widened to fp32
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_nonidentity_views_when_each_role_cannot_materialize(self) -> None:
        # Given: one allocation carrying a nonidentity transform and one direct peer
        transformed = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        direct = host_view(np.ones((2, 2), dtype=np.float32))

        # When: the unsupported view occupies each SwiGLU input role
        errors = refusals_with_each_role_replaced(
            swiglu_forward, (direct, direct), (transformed, transformed)
        )

        # Then: neither role triggers a hidden transpose or packing copy
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_refuse_cpu_when_no_rocm_swiglu_route_is_present(self) -> None:
        # Given: compatible canonical fp32 operands on the JAX CPU backend
        up_projection = host_view(np.ones((1, 2), dtype=np.float32))
        gate_projection = host_view(np.ones((1, 2), dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: swiglu_forward(up_projection, gate_projection))

        # Then: CPU multiplication does not substitute for the ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


@pytest.mark.rocm
class WhenSwiGluForwardExecutesOnRocm:
    def should_publish_an_exact_product_in_fresh_storage(self) -> None:
        # Given: exact products including the least subnormal and signed zero
        up_projection = rocm_view(
            np.asarray(
                [[1.5, -2.0], [np.finfo(np.float32).smallest_subnormal, -0.0]],
                dtype=np.float32,
            )
        )
        gate_projection = rocm_view(np.asarray([[0.0, 100.0], [100.0, 100.0]], dtype=np.float32))
        up_before = np.asarray(jax_backend.copy_to_host(up_projection)).view(np.uint32).copy()
        gate_before = np.asarray(jax_backend.copy_to_host(gate_projection)).view(np.uint32).copy()

        # When: two products execute while all source and result allocations remain live
        first = swiglu_forward(up_projection, gate_projection)
        second = swiglu_forward(up_projection, gate_projection)
        first_bits = np.asarray(jax_backend.copy_to_host(first.gated_activation)).view(np.uint32)
        second_bits = np.asarray(jax_backend.copy_to_host(second.gated_activation)).view(np.uint32)

        # Then: exact stores, descriptors, device identity, and ownership are retained
        # Independent exact saturated/zero-gate compound answers, no borrowed producer.
        expected_bits = [[0x00000000, 0xC3480000], [0x00000064, 0x80000000]]
        assert first_bits.tolist() == expected_bits
        assert second_bits.tolist() == expected_bits
        assert np.asarray(jax_backend.copy_to_host(up_projection)).view(np.uint32).tolist() == (
            up_before.tolist()
        )
        assert np.asarray(jax_backend.copy_to_host(gate_projection)).view(np.uint32).tolist() == (
            gate_before.tolist()
        )
        assert_distinct_buffers(
            (up_projection, gate_projection, first.gated_activation, second.gated_activation)
        )
        assert first.execution_disposition == DIRECT_EXECUTION
        assert first.materialization_record_count == 0
        assert first.up_projection_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert first.gate_projection_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(first.gated_activation, (2, 2), (2, 1), 4)

    def should_refuse_bfloat16_when_no_native_swiglu_route_is_claimed(self) -> None:
        # Given: one authenticated bf16 operand and one compatible fp32 operand
        bf16 = dtype_conversion(
            rocm_view(np.ones((1, 2), dtype=np.float32)),
            ElementDataType.BF16,
        ).result
        fp32 = rocm_view(np.ones((1, 2), dtype=np.float32))

        # When: bf16 occupies each direct SwiGLU tensor role
        errors = refusals_with_each_role_replaced(swiglu_forward, (fp32, fp32), (bf16, bf16))

        # Then: neither operand is silently widened to the current fp32 route
        assert all(error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE for error in errors)

    def should_fail_atomically_when_inputs_or_product_are_nonfinite(self) -> None:
        # Given: nonfinite values in each role and one finite multiplication overflow
        cases = (
            (np.inf, 1.0),
            (-np.inf, 1.0),
            (np.nan, 1.0),
            (1.0, np.inf),
            (1.0, -np.inf),
            (1.0, np.nan),
            (np.finfo(np.float32).max, 2.0),
        )

        # When: each device computation reaches its finite publication predicate
        errors: list[KernelError] = []
        for left_value, right_value in cases:
            left = rocm_view(np.asarray([[left_value]], dtype=np.float32))
            right = rocm_view(np.asarray([[right_value]], dtype=np.float32))
            errors.append(
                refusal_keeping_inputs(partial(swiglu_forward, left, right), (left, right))
            )

        # Then: every failure is typed before publication and a finite retry succeeds
        assert all(error.code is KernelErrorCode.NONFINITE for error in errors)
        up_value, gate_value = 2.0, 3.0
        retry = swiglu_forward(
            rocm_view(np.asarray([[up_value]], dtype=np.float32)),
            rocm_view(np.asarray([[gate_value]], dtype=np.float32)),
        )
        sigmoid_gate = 1.0 / (1.0 + math.exp(-gate_value))  # sigmoid(g) = 1 / (1 + e^-g)
        gated_activation = up_value * gate_value * sigmoid_gate  # u * silu(g) = u * g * sigmoid(g)
        # 2 * 3 * 0.9525741 = 5.7154448, stored as the nearest fp32 value 5.7154446 (0x40B6E4EC)
        assert np.asarray(jax_backend.copy_to_host(retry.gated_activation)).tolist() == [
            [float(np.float32(gated_activation))]
        ]
