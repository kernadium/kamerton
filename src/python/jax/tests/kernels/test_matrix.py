"""Given/When/Then coverage for python_jax JAX matrix multiplication."""

from __future__ import annotations

import gc
from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorViewClass,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_jax.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    matrix_multiplication,
)
from kamerton_jax.kernels import matrix as matrix_kernel
from kernels.kernel_test_support import (
    assert_canonical_fp32_rocm_output,
    capture_kernel_error,
    host_view,
    nonidentity_matrix_view,
    rocm_view,
)


def _capture_view_error(action: Callable[[], object]) -> TensorViewError:
    try:
        action()
    except TensorViewError as error:
        return error
    raise AssertionError("expected transformed TensorView authentication to refuse")


class WhenMatrixInputContractIsInvalid:
    def should_refuse_rank_mismatch_when_an_operand_is_not_a_matrix(self) -> None:
        # Given: one rank-one and one rank-two authenticated fp32 CPU view
        left = host_view(np.asarray([1.0, 2.0], dtype=np.float32))
        right = host_view(np.asarray([[1.0], [2.0]], dtype=np.float32))

        # When: matrix multiplication validates operand ranks
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: rank mismatch is explicit before device execution
        assert error.code is KernelErrorCode.RANK_MISMATCH

    def should_refuse_shared_dimension_mismatch_when_inner_extents_differ(self) -> None:
        # Given: two rank-two fp32 CPU views with unequal inner dimensions
        left = host_view(np.ones((1, 2), dtype=np.float32))
        right = host_view(np.ones((3, 1), dtype=np.float32))

        # When: matrix multiplication validates its contracted dimension
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: the dedicated shared-dimension refusal is returned
        assert error.code is KernelErrorCode.SHARED_DIMENSION_MISMATCH

    def should_refuse_fp16_when_the_matrix_direct_subset_requires_fp32(self) -> None:
        # Given: compatible canonical fp16 matrix views
        left = host_view(np.ones((1, 2), dtype=np.float16))
        right = host_view(np.ones((2, 1), dtype=np.float16))

        # When: matrix multiplication binds its direct storage route
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: the refused execution dtype is not silently widened
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_a_nonidentity_view_when_materialization_is_not_permitted(self) -> None:
        # Given: one matrix carrying a valid nonidentity transform descriptor
        left = nonidentity_matrix_view(host_view(np.ones((2, 2), dtype=np.float32)))
        right = host_view(np.ones((2, 1), dtype=np.float32))

        # When: a non-direct layout reaches a route with no copy permission
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: the view is honestly refused and no hidden materialization occurs
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_arbitrary_rhs_transform_when_only_exact_transpose_is_lowered(self) -> None:
        # Given: a right operand with transform metadata but unchanged physical dimensions
        right_owner = host_view(np.ones((2, 3), dtype=np.float32))
        arbitrary_transform = nonidentity_matrix_view(right_owner)
        left = host_view(np.ones((1, 2), dtype=np.float32))

        # When: the transformed right operand reaches the exact direct-layout subset
        error = capture_kernel_error(lambda: matrix_multiplication(left, arbitrary_transform))

        # Then: transformation metadata alone does not broaden the admitted class
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_when_both_operands_are_exact_transposes(self) -> None:
        # Given: shape-compatible exact transpose views on both operand boundaries
        left = jax_backend.transpose_rank_two(host_view(np.ones((2, 3), dtype=np.float32)))
        right = jax_backend.transpose_rank_two(host_view(np.ones((4, 2), dtype=np.float32)))

        # When: matrix multiplication resolves the narrowly admitted transform class
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: the single-transform route does not silently broaden to arbitrary views
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_cpu_when_no_rocm_matrix_route_is_present(self) -> None:
        # Given: otherwise valid canonical fp32 matrices on the JAX CPU backend
        left = host_view(np.ones((1, 2), dtype=np.float32))
        right = host_view(np.ones((2, 1), dtype=np.float32))

        # When: execution reaches the physically authenticated device boundary
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: CPU arithmetic is not substituted for the declared ROCm route
        assert error.code is KernelErrorCode.ROCM_DEVICE_REQUIRED


class WhenRankTwoTransposeViewIsAuthenticated:
    def should_bind_swapped_shape_and_strides_when_a_canonical_owner_is_borrowed(self) -> None:
        # Given: one asymmetric canonical owner and its complete physical descriptor
        owner = host_view(np.arange(6, dtype=np.float32).reshape(3, 2))
        owner_descriptor = owner.descriptor
        owner_pointer = jax_backend.buffer_pointer(owner)

        # When: the adapter admits the exact zero-copy logical transpose
        transposed = jax_backend.transpose_rank_two(owner)

        # Then: only the logical descriptor changes while the physical owner stays exact
        descriptor = transposed.descriptor
        assert owner.descriptor == owner_descriptor
        assert descriptor.rank == 2
        assert descriptor.shape_dimensions == (2, 3)
        assert descriptor.strides_elements == (1, 2)
        assert descriptor.storage_offset_elements == 0
        assert descriptor.storage_extent_elements == 6
        assert descriptor.storage_identity == owner_descriptor.storage_identity
        assert descriptor.axis_order == (1, 0)
        assert descriptor.transform == NormalizedLayoutTransform((1, 0), (1, 1))
        assert descriptor.element_dtype is ElementDataType.FP32
        assert transposed.view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        assert jax_backend.buffer_pointer(transposed) == owner_pointer
        assert jax_backend.is_rank_two_transpose(transposed)

    def should_retain_storage_fingerprint_when_only_the_transposed_view_survives(self) -> None:
        # Given: one transformed borrow whose source wrapper is about to leave scope
        owner = host_view(np.arange(6, dtype=np.float32).reshape(3, 2))
        transposed = jax_backend.transpose_rank_two(owner)
        descriptor = transposed.descriptor
        pointer = jax_backend.buffer_pointer(transposed)

        # When: the source wrapper is released and the surviving view is reauthenticated
        del owner
        gc.collect()
        jax_backend.reauthenticate_view(transposed)

        # Then: the retained physical binding and its immutable fingerprint remain exact
        assert transposed.descriptor == descriptor
        assert transposed.descriptor.storage_identity == descriptor.storage_identity
        assert hash(transposed.descriptor.storage_identity) == hash(descriptor.storage_identity)
        assert jax_backend.buffer_pointer(transposed) == pointer

    def should_reject_a_changed_logical_shape_when_the_descriptor_is_reauthenticated(self) -> None:
        # Given: an admitted transpose whose immutable logical shape is illicitly changed
        transposed = jax_backend.transpose_rank_two(
            host_view(np.arange(6, dtype=np.float32).reshape(3, 2))
        )
        changed = replace(transposed.descriptor, shape_dimensions=(3, 2))
        object.__setattr__(transposed, "_TensorView__descriptor", changed)

        # When: device execution reauthenticates the forged descriptor
        error = _capture_view_error(lambda: jax_backend.reauthenticate_view(transposed))

        # Then: exact descriptor mismatch is reported before the binding can be used
        assert error.code is TensorViewErrorCode.DESCRIPTOR_MISMATCH
        assert not jax_backend.is_rank_two_transpose(transposed)

    def should_reject_changed_logical_strides_when_the_descriptor_is_reauthenticated(self) -> None:
        # Given: an admitted transpose whose immutable logical strides are illicitly changed
        transposed = jax_backend.transpose_rank_two(
            host_view(np.arange(6, dtype=np.float32).reshape(3, 2))
        )
        changed = replace(transposed.descriptor, strides_elements=(1, 3))
        object.__setattr__(transposed, "_TensorView__descriptor", changed)

        # When: device execution reauthenticates the forged descriptor
        error = _capture_view_error(lambda: jax_backend.reauthenticate_view(transposed))

        # Then: exact descriptor mismatch is reported before the binding can be used
        assert error.code is TensorViewErrorCode.DESCRIPTOR_MISMATCH
        assert not jax_backend.is_rank_two_transpose(transposed)


@pytest.mark.rocm
class WhenMatrixMultiplicationExecutesOnRocm:
    def should_publish_the_exact_product_in_fresh_storage(self) -> None:
        # Given: fp32 ROCm matrices whose signed products and sums are exactly representable
        left_values = np.asarray([[1.0, 2.0, -3.0], [4.0, -5.0, 6.0]], dtype=np.float32)
        right_values = np.asarray([[7.0, 8.0], [9.0, -10.0], [11.0, 12.0]], dtype=np.float32)
        left = rocm_view(left_values)
        right = rocm_view(right_values)

        # When: matrix multiplication executes through JIT-compiled JAX on ROCm
        outcome = matrix_multiplication(left, right)
        product = np.asarray(jax_backend.copy_to_host(outcome.result))

        # Then: exact values, descriptor, device, and fresh ownership match the contract
        assert product.tolist() == [[-8.0, -48.0], [49.0, 154.0]]
        assert outcome.execution_disposition == DIRECT_EXECUTION
        assert outcome.materialization_record_count == 0
        assert outcome.left_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert outcome.right_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert_canonical_fp32_rocm_output(outcome.result, (2, 2), (2, 1), 4)
        assert jax_backend.buffer_pointer(outcome.result) not in {
            jax_backend.buffer_pointer(left),
            jax_backend.buffer_pointer(right),
        }

    def should_preserve_a_finite_subnormal_when_multiplied_by_one(self) -> None:
        # Given: the least positive fp32 subnormal and an exact multiplicative identity
        least_subnormal = np.asarray([[1]], dtype=np.uint32).view(np.float32)
        left = rocm_view(least_subnormal)
        right = rocm_view(np.asarray([[1.0]], dtype=np.float32))

        # When: the declared ROCm matrix route evaluates the one-term reduction
        outcome = matrix_multiplication(left, right)

        # Then: the finite subnormal is preserved bit-for-bit
        bits = np.asarray(jax_backend.copy_to_host(outcome.result)).view(np.uint32)
        assert bits.tolist() == [[1]]

    def should_fail_atomically_when_finite_operands_overflow(self) -> None:
        # Given: finite fp32 ROCm inputs whose one-term product is not finite
        left = rocm_view(np.asarray([[np.finfo(np.float32).max]], dtype=np.float32))
        right = rocm_view(np.asarray([[2.0]], dtype=np.float32))

        # When: matrix multiplication overflows inside the private candidate result
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: failure is typed before publication and the operation remains reusable
        assert error.code is KernelErrorCode.NONFINITE
        retry = matrix_multiplication(
            rocm_view(np.asarray([[2.0]], dtype=np.float32)),
            rocm_view(np.asarray([[3.0]], dtype=np.float32)),
        )
        assert np.asarray(jax_backend.copy_to_host(retry.result)).tolist() == [[6.0]]

    def should_execute_asymmetric_values_when_rhs_is_a_zero_copy_logical_transpose(self) -> None:
        # Given: asymmetric matrices and an [N,K] physical owner borrowed logically as [K,N]
        left = rocm_view(np.asarray([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
        owner = rocm_view(np.asarray([[5.0, 6.0], [7.0, 8.0], [9.0, 10.0]], dtype=np.float32))
        owner_descriptor = owner.descriptor
        owner_bits = np.asarray(jax_backend.copy_to_host(owner)).view(np.uint32).copy()
        right = jax_backend.transpose_rank_two(owner)

        # When: matrix multiplication contracts the physical RHS axis directly
        outcome = matrix_multiplication(left, right)
        observed = np.asarray(jax_backend.copy_to_host(outcome.result))

        # Then: values, publication, and storage prove the exact transpose-only route
        assert observed.tolist() == [[17.0, 23.0, 29.0], [39.0, 53.0, 67.0]]
        assert outcome.execution_disposition == DIRECT_EXECUTION
        assert outcome.materialization_record_count == 0
        assert outcome.left_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert outcome.right_view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        assert outcome.result.descriptor.shape_dimensions == (2, 3)
        assert owner.descriptor == owner_descriptor
        assert np.asarray(jax_backend.copy_to_host(owner)).view(np.uint32).tolist() == (
            owner_bits.tolist()
        )
        assert jax_backend.buffer_pointer(right) == jax_backend.buffer_pointer(owner)
        assert jax_backend.buffer_pointer(outcome.result) not in {
            jax_backend.buffer_pointer(left),
            jax_backend.buffer_pointer(owner),
        }

    def should_lower_rhs_axis_contraction_without_copy_when_route_is_compiled(self) -> None:
        # Given: physical ROCm operands in the exact shapes used by the transpose route
        left = rocm_view(np.ones((2, 2), dtype=np.float32))
        owner = rocm_view(np.ones((3, 2), dtype=np.float32))

        # When: JAX compiles the rank-two RHS-transpose lowering for the selected device
        lowered = matrix_kernel._execute_matrix_product_with_transposed_right.lower(
            jax_backend.logical_array(left),
            jax_backend.logical_array(owner),
        )
        stablehlo = str(lowered.compiler_ir(dialect="stablehlo"))
        executable_hlo = lowered.compile().as_text()

        # Then: both IR levels contract physical axis one without transpose or copy nodes
        assert executable_hlo is not None
        assert "stablehlo.dot_general" in stablehlo
        assert "contracting_dims = [1] x [1]" in stablehlo
        assert "stablehlo.transpose" not in stablehlo
        assert "stablehlo.copy" not in stablehlo
        assert "rhs_contracting_dims={1}" in executable_hlo
        assert "transpose(" not in executable_hlo
        assert "copy(" not in executable_hlo

    def should_execute_asymmetric_values_when_lhs_is_a_zero_copy_logical_transpose(self) -> None:
        # Given: physical [batch,output] gradient storage borrowed logically as [output,batch]
        owner = rocm_view(np.asarray([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32))
        right = rocm_view(
            np.asarray(
                [[7.0, 8.0, 9.0, 10.0], [11.0, 12.0, 13.0, 14.0]],
                dtype=np.float32,
            )
        )
        left = jax_backend.transpose_rank_two(owner)
        owner_descriptor = owner.descriptor
        owner_pointer = jax_backend.buffer_pointer(owner)

        # When: matrix multiplication contracts the physical LHS batch axis directly
        outcome = matrix_multiplication(left, right)
        observed = np.asarray(jax_backend.copy_to_host(outcome.result))

        # Then: weight-gradient values are exact without transforming physical storage
        assert observed.tolist() == [
            [51.0, 56.0, 61.0, 66.0],
            [69.0, 76.0, 83.0, 90.0],
            [87.0, 96.0, 105.0, 114.0],
        ]
        assert outcome.left_view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET
        assert outcome.right_view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert outcome.materialization_record_count == 0
        assert owner.descriptor == owner_descriptor
        assert jax_backend.buffer_pointer(left) == owner_pointer
        assert jax_backend.buffer_pointer(outcome.result) not in {
            owner_pointer,
            jax_backend.buffer_pointer(right),
        }

    def should_lower_lhs_axis_contraction_without_copy_when_route_is_compiled(self) -> None:
        # Given: physical operands in the exact shapes used by projection weight gradients
        owner = rocm_view(np.ones((2, 3), dtype=np.float32))
        right = rocm_view(np.ones((2, 4), dtype=np.float32))

        # When: JAX compiles the rank-two LHS-transpose lowering on physical ROCm
        lowered = matrix_kernel._execute_matrix_product_with_transposed_left.lower(
            jax_backend.logical_array(owner),
            jax_backend.logical_array(right),
        )
        stablehlo = str(lowered.compiler_ir(dialect="stablehlo"))
        executable_hlo = lowered.compile().as_text()

        # Then: both IR levels contract physical axis zero without transpose or copy nodes
        assert executable_hlo is not None
        assert "stablehlo.dot_general" in stablehlo
        assert "contracting_dims = [0] x [0]" in stablehlo
        assert "stablehlo.transpose" not in stablehlo
        assert "stablehlo.copy" not in stablehlo
        assert "lhs_contracting_dims={0}" in executable_hlo
        assert "rhs_contracting_dims={0}" in executable_hlo
        assert "transpose(" not in executable_hlo
        assert "copy(" not in executable_hlo
