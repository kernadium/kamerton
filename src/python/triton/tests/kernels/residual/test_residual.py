"""Given/When/Then tests for project-owned Triton residual kernels."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    NormalizedLayoutTransform,
    TensorViewClass,
)
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelError,
    KernelErrorCode,
    residual_backward,
    residual_forward,
)
from tests.kernels.kernel_view_test_support import every_view_class, rank_two_view, require_gpu


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected residual kernel execution to fail")


class WhenResidualExecutionHasNoGpuSurface:
    def should_refuse_instead_of_falling_back_to_cpu_numerics(self) -> None:
        # Given: valid rank-two fp32 TensorViews backed only by CPU storage
        left = torch_backend.admit_tensor(
            torch.tensor([[1.0, 2.0]], dtype=torch.float32),
            NormalizedLayoutTransform.identity(2),
        )
        right = torch_backend.admit_tensor(
            torch.tensor([[3.0, 4.0]], dtype=torch.float32),
            NormalizedLayoutTransform.identity(2),
        )

        # When: residual forward reaches its execution-surface boundary
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: a typed GPU refusal is returned and no CPU arithmetic route exists
        assert error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE

    def should_refuse_fp16_before_any_backend_route_is_considered(self) -> None:
        # Given: shape-compatible fp16 views, which are not a v1 training compute mode
        left = torch_backend.admit_tensor(
            torch.tensor([[1.0]], dtype=torch.float16),
            NormalizedLayoutTransform.identity(2),
        )
        right = torch_backend.admit_tensor(
            torch.tensor([[2.0]], dtype=torch.float16),
            NormalizedLayoutTransform.identity(2),
        )

        # When: residual forward validates its closed dtype routes
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: unsupported dtype is explicit rather than silently widened or substituted
        assert error.code is KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE

    def should_refuse_mixed_storage_dtypes_before_launch(self) -> None:
        # Given: equal-shaped CPU views with different declared storage dtypes
        left = torch_backend.admit_tensor(
            torch.tensor([[1.0]], dtype=torch.float32),
            NormalizedLayoutTransform.identity(2),
        )
        right = torch_backend.admit_tensor(
            torch.tensor([[2.0]], dtype=torch.bfloat16),
            NormalizedLayoutTransform.identity(2),
        )

        # When: residual forward binds one monomorphic storage route
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: dtype disagreement is returned before device or runtime probing
        assert error.code is KernelErrorCode.DTYPE_MISMATCH


@pytest.mark.rocm
class WhenResidualForwardExecutesOnTriton:
    @every_view_class
    def should_add_directly_when_each_layout_class_occupies_each_input_role(
        self,
        view_class: TensorViewClass,
    ) -> None:
        # Given: one named layout class for both fp32 residual-forward tensor roles
        device = require_gpu()
        residual_view = rank_two_view(
            [1.0, -2.0, 3.0, 4.0, 5.0, -6.0],
            (2, 3),
            view_class,
            dtype=torch.float32,
            device=device,
        )
        projection_view = rank_two_view(
            [3.0, 2.0, -1.0, 0.5, -2.0, 1.0],
            (2, 3),
            view_class,
            dtype=torch.float32,
            device=device,
        )
        expected = [[4.0, 0.0, 2.0], [4.5, 3.0, -5.0]]

        # When: the pair executes through the project-owned Triton kernel without materializing
        result = residual_forward(residual_view, projection_view)

        # Then: values, route observations, canonical output layout, and freshness are exact
        output = result.next_residual_stream
        assert torch_backend.logical_tensor(output).tolist() == expected
        assert result.residual_stream_view_class is view_class
        assert result.down_projection_view_class is view_class
        assert result.execution_disposition == DIRECT_EXECUTION
        assert result.materialization_record_count == 0
        assert output.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert output.descriptor.storage_identity not in {
            residual_view.descriptor.storage_identity,
            projection_view.descriptor.storage_identity,
        }

    def should_store_the_declared_bfloat16_result_after_fp32_evaluation(self) -> None:
        # Given: exactly representable finite bf16 operands on an executable GPU
        device = require_gpu()
        left = rank_two_view(
            [1.0, 1.0078125, 0.25, 8.0, -4.0, 0.5],
            (2, 3),
            TensorViewClass.OFFSET_CONTIGUOUS,
            dtype=torch.bfloat16,
            device=device,
        )
        right = rank_two_view(
            [0.00390625, 0.00390625, 0.75, -2.0, 1.0, 0.5],
            (2, 3),
            TensorViewClass.STRIDED_NONCONTIGUOUS,
            dtype=torch.bfloat16,
            device=device,
        )

        # When: residual addition evaluates in fp32 and performs its declared bf16 store
        result = residual_forward(left, right).next_residual_stream

        # Then: the destination dtype and every exact bf16 value are preserved
        result_tensor = torch_backend.logical_tensor(result)
        assert result_tensor.dtype is torch.bfloat16
        assert result_tensor.view(torch.uint16).tolist() == [
            [0x3F80, 0x3F82, 0x3F80],
            [0x40C0, 0xC040, 0x3F80],
        ]

    def should_refuse_atomically_when_fp32_result_rounds_to_nonfinite_bfloat16(self) -> None:
        # Given: finite bf16 operands 0x7f7f and 0x7b01 whose finite fp32 sum rounds to infinity
        device = require_gpu()
        left = torch_backend.admit_tensor(
            torch.tensor([[0x7F7F]], dtype=torch.uint16, device=device).view(torch.bfloat16),
            NormalizedLayoutTransform.identity(2),
        )
        right = torch_backend.admit_tensor(
            torch.tensor([[0x7B01]], dtype=torch.uint16, device=device).view(torch.bfloat16),
            NormalizedLayoutTransform.identity(2),
        )

        # When: residual addition reaches the declared bf16 destination-rounding boundary
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: strict execution refuses before the rounded infinity becomes observable
        assert error.code is KernelErrorCode.NONFINITE

    def should_refuse_atomically_when_finite_binary32_addition_overflows(self) -> None:
        # Given: finite maximum-binary32 GPU operands whose residual sum is infinite
        device = require_gpu()
        maximum_binary32 = 3.4028234663852886e38
        left = torch_backend.admit_tensor(
            torch.tensor([[maximum_binary32]], dtype=torch.float32, device=device),
            NormalizedLayoutTransform.identity(2),
        )
        right = torch_backend.admit_tensor(
            torch.tensor([[maximum_binary32]], dtype=torch.float32, device=device),
            NormalizedLayoutTransform.identity(2),
        )

        # When: fp32 residual evaluation overflows inside the Triton kernel
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: the typed operation fails before its newly allocated result becomes observable
        assert error.code is KernelErrorCode.NONFINITE


@pytest.mark.rocm
class WhenResidualBackwardExecutesOnTriton:
    @every_view_class
    def should_produce_two_fresh_canonical_copies_when_each_layout_class_is_used(
        self,
        view_class: TensorViewClass,
    ) -> None:
        # Given: one fp32 result-gradient TensorView from the named admitted layout class
        device = require_gpu()
        input_view = rank_two_view(
            [1.0, -2.0, 3.0, 4.0, 5.0, -6.0],
            (2, 3),
            view_class,
            dtype=torch.float32,
            device=device,
        )
        expected = [[1.0, -2.0, 3.0], [4.0, 5.0, -6.0]]

        # When: residual backward duplicates the logical gradient through its Triton kernel
        result = residual_backward(input_view)

        # Then: both outputs are exact, direct, canonical, fresh, and mutually nonaliasing
        residual_gradient = result.residual_stream_gradient
        projection_gradient = result.down_projection_gradient
        assert torch_backend.logical_tensor(residual_gradient).tolist() == expected
        assert torch_backend.logical_tensor(projection_gradient).tolist() == expected
        assert result.result_gradient_view_class is view_class
        assert result.execution_disposition == DIRECT_EXECUTION
        assert result.materialization_record_count == 0
        assert residual_gradient.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert projection_gradient.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        identities = {
            input_view.descriptor.storage_identity,
            residual_gradient.descriptor.storage_identity,
            projection_gradient.descriptor.storage_identity,
        }
        assert len(identities) == 3

    def should_preserve_finite_bfloat16_bits_when_both_gradients_are_stored(self) -> None:
        # Given: bf16 signed zero, least subnormal, and signed unit payloads on the GPU
        device = require_gpu()
        expected_bits = [[0x8000, 0x0001], [0x3F80, 0xBF80]]
        tensor = (
            torch.tensor(
                [0x8000, 0x0001, 0x3F80, 0xBF80],
                dtype=torch.uint16,
                device=device,
            )
            .view(torch.bfloat16)
            .reshape(2, 2)
        )
        gradient = torch_backend.admit_tensor(
            tensor,
            NormalizedLayoutTransform.identity(2),
        )

        # When: residual backward performs both declared bf16 stores through Triton
        result = residual_backward(gradient)

        # Then: both fresh outputs retain every exact finite storage bit pattern
        assert (
            torch_backend.logical_tensor(result.residual_stream_gradient)
            .view(torch.uint16)
            .tolist()
            == expected_bits
        )
        assert (
            torch_backend.logical_tensor(result.down_projection_gradient)
            .view(torch.uint16)
            .tolist()
            == expected_bits
        )

    def should_refuse_atomically_when_a_nonfinite_input_reaches_the_strict_boundary(self) -> None:
        # Given: one nonfinite value in an otherwise admitted GPU result gradient
        device = require_gpu()
        gradient = torch_backend.admit_tensor(
            torch.tensor([[1.0, float("inf")]], dtype=torch.float32, device=device),
            NormalizedLayoutTransform.identity(2),
        )

        # When: the Triton kernel publishes its nonfinite observation
        error = _capture_kernel_error(lambda: residual_backward(gradient))

        # Then: the typed operation fails before either fresh result becomes observable
        assert error.code is KernelErrorCode.NONFINITE


@pytest.mark.rocm
class WhenResidualKernelsSpanSeveralBlocks:
    def should_keep_every_element_exact_when_the_last_block_is_partial(self) -> None:
        # Given: 3 x 1100 fp32 operands, four 1,024-element blocks with the last one partial
        device = require_gpu()
        left_values = torch.arange(3300, dtype=torch.float32, device=device).reshape(3, 1100) / 64
        right_values = torch.full((3, 1100), 0.5, dtype=torch.float32, device=device)
        identity = NormalizedLayoutTransform.identity(2)
        left = torch_backend.admit_tensor(left_values, identity)
        right = torch_backend.admit_tensor(right_values, identity)

        # When: forward adds the pair and backward copies one gradient into two results
        forward = residual_forward(left, right).next_residual_stream
        backward = residual_backward(left)

        # Then: every element is its own exact sum or copy, including the partial block's tail
        assert torch.equal(torch_backend.logical_tensor(forward), left_values + right_values)
        for gradient in (backward.residual_stream_gradient, backward.down_projection_gradient):
            assert torch.equal(torch_backend.logical_tensor(gradient), left_values)

    def should_refuse_when_only_the_partial_block_holds_a_nonfinite_value(self) -> None:
        # Given: finite 3 x 1100 operands except one NaN in the last element of the partial block
        device = require_gpu()
        right_values = torch.full((3, 1100), 0.5, dtype=torch.float32, device=device)
        right_values[-1, -1] = float("nan")
        identity = NormalizedLayoutTransform.identity(2)
        left = torch_backend.admit_tensor(torch.ones((3, 1100), device=device), identity)
        right = torch_backend.admit_tensor(right_values, identity)

        # When: the blocked forward kernel reaches the masked tail
        error = _capture_kernel_error(lambda: residual_forward(left, right))

        # Then: the tail's lane still raises the strict flag
        assert error.code is KernelErrorCode.NONFINITE
