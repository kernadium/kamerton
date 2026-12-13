"""Given/When/Then validation and refusal tests for Triton dense operations."""

from __future__ import annotations

import importlib.util
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import (
    KernelError,
    KernelErrorCode,
    dense_backward,
    dense_forward,
)
from kamerton_triton.kernels import _launch_support as launch
from tests.kernels.kernel_view_test_support import view


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected dense kernel execution to fail")


def _valid_operands() -> tuple[TensorView, TensorView, TensorView, TensorView]:
    return (
        view([[1.0, 2.0], [3.0, 4.0]]),
        view([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        view([0.5, -1.0, 2.0]),
        view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
    )


class WhenDenseExecutionHasNoGpuSurface:
    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param("forward", id="dense_forward"),
            pytest.param("backward", id="dense_backward"),
        ],
    )
    def should_refuse_instead_of_using_cpu_framework_numerics(self, operation: str) -> None:
        # Given: complete, shape-compatible fp32 TensorViews backed only by CPU storage
        input_view, weight, bias, result_gradient = _valid_operands()

        # When: the selected operation reaches its execution-surface boundary
        if operation == "forward":
            error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))
        else:
            error = _capture_kernel_error(
                lambda: dense_backward(input_view, weight, result_gradient)
            )

        # Then: a typed GPU refusal is returned and no Torch numerical fallback is attempted
        assert error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE

    def should_refuse_framework_autograd_before_device_dispatch(self) -> None:
        # Given: one otherwise valid input that requests framework-owned differentiation
        input_view = view([[1.0, 2.0]], requires_grad=True)
        weight = view([[1.0, 2.0]])
        bias = view([0.0])

        # When: dense forward validates the project-owned manual-core boundary
        error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))

        # Then: autograd cannot enter even though the CPU device is also unsupported
        assert error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_refuse_when_dispatch_reaches_an_absent_triton_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid operands past the device capability boundary but no discoverable runtime
        input_view, weight, bias, _result_gradient = _valid_operands()
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: dense forward resolves its project-owned kernel dispatch surface
        error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))

        # Then: absence is a typed refusal and does not select a substitute implementation
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenDenseDescriptorsViolateTheClosedContract:
    @pytest.mark.parametrize(
        ("role", "operation"),
        [
            pytest.param("input", "forward", id="forward_input_rank"),
            pytest.param("weight", "forward", id="forward_weight_rank"),
            pytest.param("bias", "forward", id="forward_bias_rank"),
            pytest.param("input", "backward", id="backward_input_rank"),
            pytest.param("weight", "backward", id="backward_weight_rank"),
            pytest.param("result_gradient", "backward", id="backward_result_gradient_rank"),
        ],
    )
    def should_reject_before_dispatch_when_any_role_has_wrong_rank(
        self,
        role: str,
        operation: str,
    ) -> None:
        # Given: one rank-invalid role alongside otherwise compatible CPU operands
        input_view, weight, bias, result_gradient = _valid_operands()
        replacements = {
            "input": view([1.0, 2.0]),
            "weight": view([1.0, 2.0]),
            "bias": view([[0.5, -1.0, 2.0]]),
            "result_gradient": view([1.0, 2.0, 3.0]),
        }
        if role == "input":
            input_view = replacements[role]
        elif role == "weight":
            weight = replacements[role]
        elif role == "bias":
            bias = replacements[role]
        else:
            result_gradient = replacements[role]

        # When: the selected operation validates its complete rank relation
        if operation == "forward":
            error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))
        else:
            error = _capture_kernel_error(
                lambda: dense_backward(input_view, weight, result_gradient)
            )

        # Then: rank mismatch remains distinct from dimension and capability failures
        assert error.code is KernelErrorCode.RANK_MISMATCH

    @pytest.mark.parametrize(
        "case",
        [
            pytest.param("forward_shared", id="forward_shared_dimension"),
            pytest.param("forward_bias", id="forward_bias_width"),
            pytest.param("backward_shared", id="backward_shared_dimension"),
            pytest.param("backward_batch", id="backward_batch_size"),
            pytest.param("backward_output", id="backward_output_width"),
        ],
    )
    def should_reject_before_dispatch_when_coupled_dimensions_differ(self, case: str) -> None:
        # Given: one adversarial shape relation with valid positive storage extents
        input_view, weight, bias, result_gradient = _valid_operands()
        if case == "forward_shared":
            input_view = view([[1.0]])
        elif case == "forward_bias":
            bias = view([0.0])
        elif case == "backward_shared":
            weight = view([[1.0], [2.0], [3.0]])
        elif case == "backward_batch":
            result_gradient = view([[1.0, 2.0, 3.0]])
        elif case == "backward_output":
            result_gradient = view([[1.0], [2.0]])

        # When: the relevant full shape relation is checked
        if case.startswith("forward"):
            error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))
        else:
            error = _capture_kernel_error(
                lambda: dense_backward(input_view, weight, result_gradient)
            )

        # Then: dimension mismatch is typed before any unavailable-device observation
        assert error.code is KernelErrorCode.DIMENSION_MISMATCH

    @pytest.mark.parametrize(
        ("operation", "changed_role"),
        [
            pytest.param("forward", "input", id="forward_input_fp16"),
            pytest.param("forward", "weight", id="forward_weight_mixed_bf16"),
            pytest.param("forward", "bias", id="forward_bias_mixed_bf16"),
            pytest.param("backward", "input", id="backward_input_fp16"),
            pytest.param("backward", "weight", id="backward_weight_mixed_bf16"),
            pytest.param("backward", "result_gradient", id="backward_gradient_mixed_bf16"),
        ],
    )
    def should_reject_before_dispatch_when_storage_route_is_not_monomorphic(
        self,
        operation: str,
        changed_role: str,
    ) -> None:
        # Given: either an unsupported all-fp16 route or one mixed bf16 operand
        target_dtype = torch.float16 if changed_role == "input" else torch.bfloat16
        input_view, weight, bias, result_gradient = _valid_operands()
        if changed_role == "input":
            input_view = torch_backend.admit_tensor(
                torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=target_dtype),
                NormalizedLayoutTransform.identity(2),
            )
            if operation == "forward":
                weight = torch_backend.admit_tensor(
                    torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=target_dtype),
                    NormalizedLayoutTransform.identity(2),
                )
                bias = torch_backend.admit_tensor(
                    torch.tensor([0.0, 0.0, 0.0], dtype=target_dtype),
                    NormalizedLayoutTransform.identity(1),
                )
            else:
                weight = torch_backend.admit_tensor(
                    torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=target_dtype),
                    NormalizedLayoutTransform.identity(2),
                )
                result_gradient = torch_backend.admit_tensor(
                    torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=target_dtype),
                    NormalizedLayoutTransform.identity(2),
                )
        elif changed_role == "weight":
            weight = torch_backend.admit_tensor(
                torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=target_dtype),
                NormalizedLayoutTransform.identity(2),
            )
        elif changed_role == "bias":
            bias = torch_backend.admit_tensor(
                torch.tensor([0.0, 0.0, 0.0], dtype=target_dtype),
                NormalizedLayoutTransform.identity(1),
            )
        else:
            result_gradient = torch_backend.admit_tensor(
                torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=target_dtype),
                NormalizedLayoutTransform.identity(2),
            )

        # When: route identity is bound before capability probing
        if operation == "forward":
            error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))
        else:
            error = _capture_kernel_error(
                lambda: dense_backward(input_view, weight, result_gradient)
            )

        # Then: unsupported uniform routes and mixed routes remain distinguishable
        expected = (
            KernelErrorCode.UNSUPPORTED_ELEMENT_DTYPE
            if changed_role == "input"
            else KernelErrorCode.DTYPE_MISMATCH
        )
        assert error.code is expected


class WhenDenseOutputPublicationViolatesOwnershipOrExtent:
    def should_reject_when_an_output_reuses_any_input_storage_identity(self) -> None:
        # Given: one admitted view supplied as both a borrowed input and purported fresh output
        input_view = view([[1.0]])

        # When: the dense publication guard authenticates ordinary output ownership
        error = _capture_kernel_error(
            lambda: launch.require_fresh_outputs((input_view,), (input_view,), "dense")
        )

        # Then: aliasing is rejected independently of device availability or numerical values
        assert error.code is KernelErrorCode.OUTPUT_ALIASING

    def should_reject_when_two_backward_outputs_share_one_storage_identity(self) -> None:
        # Given: a valid input and two purported backward outputs over the same exact allocation
        input_view = view([[1.0]])
        repeated_output = view([[2.0]])

        # When: the three-way ownership guard sees a repeated output identity
        error = _capture_kernel_error(
            lambda: launch.require_fresh_outputs(
                (input_view,),
                (repeated_output, repeated_output),
                "dense",
            )
        )

        # Then: mutual output aliasing fails even though neither output aliases the input
        assert error.code is KernelErrorCode.OUTPUT_ALIASING

    def should_reject_before_allocation_when_a_derived_output_extent_overflows(self) -> None:
        # Given: positive dimensions whose product is one beyond the unsigned-64 extent
        overflowing_shape = (1 << 63, 2)

        # When: dense output planning checks the derived element count
        error = _capture_kernel_error(lambda: launch.require_extent(overflowing_shape, "dense"))

        # Then: the stable extent refusal fires before a backend allocation is attempted
        assert error.code is KernelErrorCode.EXTENT_OVERFLOW

    def should_accept_when_a_derived_output_extent_reaches_the_unsigned_64_boundary(self) -> None:
        # Given: positive dimensions whose product is exactly the maximum unsigned-64 count
        boundary_shape = ((1 << 64) - 1, 1)

        # When: dense output planning checks the non-overflowing boundary
        launch.require_extent(boundary_shape, "dense")

        # Then: the extent guard returns normally and leaves allocation feasibility to the backend
        assert boundary_shape[0] * boundary_shape[1] == (1 << 64) - 1
