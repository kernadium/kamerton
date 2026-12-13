"""Given/When/Then boundary tests for standalone Triton matrix multiplication."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewError,
    TensorViewErrorCode,
)
from kamerton_triton.data_type.layout import MAXIMUM_UNSIGNED_64
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    matrix_multiplication,
)
from kamerton_triton.kernels.matrix import _matrix_multiplication_support as support
from tests.kernels.activation.activation_test_support import capture_kernel_error
from tests.kernels.kernel_launch_test_support import FAKE_DEFAULT_TILE
from tests.kernels.kernel_view_test_support import every_view_class, rank_two_view, view
from tests.kernels.matrix_multiplication.matrix_multiplication_test_support import (
    FakeMatrixMultiplicationModule,
    install_fake_route,
)

_VIEW_CLASSES = tuple(TensorViewClass)


def _valid_pair(
    *,
    dtype: torch.dtype = torch.float32,
) -> tuple[TensorView, TensorView]:
    return (
        view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=dtype),
        view([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]], dtype=dtype),
    )


def _capture_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenMatrixMultiplicationOperandsViolateTheClosedContract:
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("left", id="left"),
            pytest.param("right", id="right"),
        ),
    )
    def should_refuse_rank_before_capability_dispatch(self, role: str) -> None:
        # Given: one rank-one operand and one otherwise compatible matrix
        left, right = _valid_pair()
        if role == "left":
            left = view([1.0, 2.0, 3.0])
        else:
            right = view([1.0, 2.0, 3.0])

        # When: the exact [M,K] x [K,N] structural boundary is checked
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: rank has its stable identity before unavailable-device observation
        assert error.code is KernelErrorCode.RANK_MISMATCH

    def should_refuse_a_mismatched_shared_dimension(self) -> None:
        # Given: rank-two [2,3] and [2,2] operands
        left = view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        right = view([[1.0, 2.0], [3.0, 4.0]])

        # When: the shared K dimension is compared
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: the ARCH-001 matrix-specific reason is preserved
        assert error.code is KernelErrorCode.SHARED_DIMENSION_MISMATCH

    @pytest.mark.parametrize(
        ("left_dtype", "right_dtype"),
        [
            pytest.param(torch.float16, torch.float16, id="uniform_fp16"),
            pytest.param(torch.float32, torch.bfloat16, id="mixed_fp32_bf16"),
            pytest.param(torch.float64, torch.float64, id="uniform_fp64"),
        ],
    )
    def should_refuse_unsupported_or_mixed_storage_as_one_matrix_route(
        self,
        left_dtype: torch.dtype,
        right_dtype: torch.dtype,
    ) -> None:
        # Given: a shape-valid route outside one monomorphic fp32 or bf16 pair
        left = view([[1.0, 2.0]], dtype=left_dtype)
        right = view([[1.0], [2.0]], dtype=right_dtype)

        # When: matrix storage identity is resolved
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: no silent conversion or alternate framework kernel is selected
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE

    def should_refuse_cpu_and_framework_autograd_routes(self) -> None:
        # Given: ordinary CPU matrices and a left matrix requesting Torch autograd
        cpu_left, cpu_right = _valid_pair()
        autograd_left = view([[1.0, 2.0, 3.0]], requires_grad=True)
        autograd_right = view([[1.0], [2.0], [3.0]])

        # When: both otherwise valid routes reach the manual-core device boundary
        cpu_error = capture_kernel_error(lambda: matrix_multiplication(cpu_left, cpu_right))
        autograd_error = capture_kernel_error(
            lambda: matrix_multiplication(autograd_left, autograd_right)
        )

        # Then: neither CPU GEMM nor framework differentiation substitutes for Triton
        assert cpu_error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE
        assert autograd_error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_translate_an_absent_runtime_to_typed_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetic executable storage but no discoverable Triton runtime
        left, right = _valid_pair()
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: the shared dense GEMM module is resolved
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: absence remains typed and no framework numerical path appears
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenMatrixMultiplicationReauthenticatesBothDirectOperands:
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("left", id="left"),
            pytest.param("right", id="right"),
        ),
    )
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("metadata", id="metadata"),
            pytest.param("storage", id="storage"),
        ),
    )
    def should_dispatch_nothing_after_post_admission_rebinding(
        self,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
        mutation: str,
    ) -> None:
        # Given: one admitted operand whose live shape or storage changes afterward
        module = install_fake_route(monkeypatch)
        left, right = _valid_pair()
        target = left if role == "left" else right
        tensor = torch_backend.logical_tensor(target)
        if mutation == "metadata":
            tensor.resize_(12)
        else:
            replacement = torch.empty_like(tensor)
            tensor.set_(
                replacement.untyped_storage(),
                0,
                replacement.size(),
                replacement.stride(),
            )
        published = _capture_publications(monkeypatch)

        # When: both live bindings are authenticated before descriptor-derived reads
        with pytest.raises(TensorViewError) as captured:
            matrix_multiplication(left, right)

        # Then: stale bindings neither dispatch the shared GEMM nor publish output
        assert captured.value.code in {
            TensorViewErrorCode.SHAPE_MISMATCH,
            TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
        }
        assert module._clear_flag_kernel.grids == []
        assert module._strided_matrix_product_kernel.grids == []
        assert published == []


@pytest.mark.parametrize(
    "role",
    (
        pytest.param("left", id="left"),
        pytest.param("right", id="right"),
    ),
)
@every_view_class
@pytest.mark.parametrize(
    ("dtype", "element_dtype"),
    [
        pytest.param(torch.float32, ElementDataType.FP32, id="fp32"),
        pytest.param(torch.bfloat16, ElementDataType.BF16, id="bf16"),
    ],
)
class WhenEveryMatrixLayoutAndComputeRouteIsAdmitted:
    def should_launch_the_shared_gemm_with_exact_orientation_and_fresh_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
        view_class: TensorViewClass,
        dtype: torch.dtype,
        element_dtype: ElementDataType,
    ) -> None:
        # Given: one selected direct layout in one operand role
        module = install_fake_route(monkeypatch)
        contiguous = TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        left = rank_two_view(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            (2, 3),
            view_class if role == "left" else contiguous,
            dtype=dtype,
            device=torch.device("cpu"),
        )
        right = rank_two_view(
            [7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
            (3, 2),
            view_class if role == "right" else contiguous,
            dtype=dtype,
            device=torch.device("cpu"),
        )

        # When: standalone matrix multiplication launches the shared dense product kernel
        execution = matrix_multiplication(left, right)

        # Then: [K,N] is read where it is stored, with the default tile and no bias
        arguments = module.calls[-1]
        assert arguments[5:8] == (2, 2, 3)
        assert arguments[8:11] == (
            left.descriptor.storage_offset_elements,
            left.descriptor.strides_elements[0],
            left.descriptor.strides_elements[1],
        )
        assert arguments[11:14] == (
            right.descriptor.storage_offset_elements,
            right.descriptor.strides_elements[0],
            right.descriptor.strides_elements[1],
        )
        assert module.options[-1] == {
            "has_bias": False,
            "result_is_bfloat16": element_dtype is ElementDataType.BF16,
            **FAKE_DEFAULT_TILE,
        }
        assert module._strided_matrix_product_kernel.grids == [(1, 1)]
        assert execution.tile_choice.choice_source == "default"
        assert execution.result.descriptor.shape_dimensions == (2, 2)
        assert execution.result.descriptor.element_dtype is element_dtype
        assert execution.result.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert execution.result.descriptor.storage_identity not in {
            left.descriptor.storage_identity,
            right.descriptor.storage_identity,
        }
        assert execution.left_view_class is left.view_class
        assert execution.right_view_class is right.view_class
        assert execution.execution_disposition == DIRECT_EXECUTION
        assert execution.materialization_record_count == 0
        assert not hasattr(execution, "cache")


class WhenMatrixMultiplicationFailsBehindItsPrivateBoundary:
    @pytest.mark.parametrize(
        ("module", "expected"),
        [
            pytest.param(
                FakeMatrixMultiplicationModule(nonfinite=True),
                KernelErrorCode.NONFINITE,
                id="nonfinite",
            ),
            pytest.param(
                FakeMatrixMultiplicationModule(fail=True),
                KernelErrorCode.KERNEL_EXECUTION_FAILED,
                id="kernel_failure",
            ),
        ],
    )
    def should_publish_no_partial_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module: FakeMatrixMultiplicationModule,
        expected: KernelErrorCode,
    ) -> None:
        # Given: a valid route whose private execution reports failure
        install_fake_route(monkeypatch, module)
        left, right = _valid_pair()
        published = _capture_publications(monkeypatch)

        # When: the status barrier is reached
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: no ordinary result crosses the public boundary
        assert error.code is expected
        assert published == []

    def should_translate_private_allocation_failure_before_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid route whose fresh result allocation fails
        module = install_fake_route(monkeypatch)
        left, right = _valid_pair()

        def fail_allocation(*_arguments: object) -> object:
            raise RuntimeError("synthetic allocation failure")

        monkeypatch.setattr(torch_backend, "allocate_tensor", fail_allocation)

        # When: matrix multiplication prepares private storage
        error = capture_kernel_error(lambda: matrix_multiplication(left, right))

        # Then: allocation is typed and no kernel dispatch occurs
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert module._clear_flag_kernel.grids == []


class WhenMatrixMultiplicationPlansItsResultExtent:
    def should_accept_the_maximum_governed_product(self) -> None:
        # Given: result dimensions whose product is exactly the unsigned-64 maximum
        dimensions = (MAXIMUM_UNSIGNED_64, 1)

        # When: allocation-independent extent planning runs
        extent = support.require_result_extent(dimensions)

        # Then: the exact unsigned-64 boundary remains representable
        assert extent == MAXIMUM_UNSIGNED_64

    def should_refuse_unsigned_64_result_product_overflow(self) -> None:
        # Given: positive result dimensions whose product exceeds unsigned-64
        # When: allocation-independent extent planning runs
        error = capture_kernel_error(lambda: support.require_result_extent((1 << 63, 2)))

        # Then: no wrapped grid or allocation count can escape
        assert error.code is KernelErrorCode.EXTENT_OVERFLOW
