"""Given/When/Then public-boundary tests for Triton dtype conversion."""

from __future__ import annotations

import importlib.util

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass
from kamerton_triton.data_type.layout import MAXIMUM_UNSIGNED_64
from kamerton_triton.kernels import (
    DIRECT_EXECUTION,
    KernelErrorCode,
    dtype_conversion,
)
from kamerton_triton.kernels import _launch_support as launch
from kamerton_triton.kernels.conversion import _dtype_conversion_support as support
from tests.kernels.activation.activation_test_support import capture_kernel_error
from tests.kernels.dtype_conversion.dtype_conversion_test_support import (
    FakeDTypeConversionModule,
    contiguous_view,
    install_fake_route,
)
from tests.kernels.kernel_view_test_support import layout_view, view

_ROUTES = (
    (torch.float32, ElementDataType.FP32),
    (torch.float32, ElementDataType.BF16),
    (torch.bfloat16, ElementDataType.BF16),
    (torch.bfloat16, ElementDataType.FP32),
)


def _capture_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenDTypeConversionResolvesItsClosedRoute:
    def should_refuse_destination_before_inspecting_an_unsupported_source(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: both an fp64 source and destination are outside the closed route matrix
        source = view([float("nan")], dtype=torch.float64)
        inspected: list[TensorView] = []

        def inspect(candidate: TensorView) -> None:
            inspected.append(candidate)

        monkeypatch.setattr(
            torch_backend,
            "reauthenticate_view",
            inspect,
        )

        # When: the public boundary resolves destination precedence
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP64))

        # Then: destination refusal wins before source traversal or dispatch
        assert error.code is KernelErrorCode.UNSUPPORTED_DESTINATION_DTYPE
        assert inspected == []

    @pytest.mark.parametrize(
        ("source_dtype", "destination_dtype"),
        [
            pytest.param(torch.float64, ElementDataType.FP32, id="fp64_to_fp32"),
            pytest.param(torch.float16, ElementDataType.BF16, id="fp16_to_bf16"),
        ],
    )
    def should_refuse_every_route_outside_the_fp32_bf16_matrix(
        self,
        source_dtype: torch.dtype,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: a source/destination combination outside the implemented fp32/bf16 matrix
        source = view([1.0], dtype=source_dtype)

        # When: route validation runs before device observation
        error = capture_kernel_error(lambda: dtype_conversion(source, destination_dtype))

        # Then: no alternate precision or framework conversion substitutes for the route
        assert error.code is KernelErrorCode.UNSUPPORTED_SOURCE_DTYPE

    def should_refuse_cpu_and_framework_autograd_execution(self) -> None:
        # Given: ordinary CPU storage and a source requesting Torch autograd
        cpu_source = view([1.0])
        autograd_source = view([1.0], requires_grad=True)

        # When: both otherwise valid fp32 routes reach the manual-core boundary
        cpu_error = capture_kernel_error(lambda: dtype_conversion(cpu_source, ElementDataType.FP32))
        autograd_error = capture_kernel_error(
            lambda: dtype_conversion(autograd_source, ElementDataType.FP32)
        )

        # Then: neither CPU numerics nor framework differentiation substitutes for Triton
        assert cpu_error.code is KernelErrorCode.GPU_DEVICE_UNAVAILABLE
        assert autograd_error.code is KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED

    def should_translate_an_absent_runtime_to_typed_refusal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetic executable storage but no discoverable Triton runtime
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: conversion resolves its dedicated project-owned device IR
        error = capture_kernel_error(lambda: dtype_conversion(view([1.0]), ElementDataType.FP32))

        # Then: runtime absence cannot select Torch conversion or CPU numerics
        assert error.code is KernelErrorCode.TRITON_RUNTIME_UNAVAILABLE


class WhenDTypeConversionAuthenticatesItsDirectSource:
    @pytest.mark.parametrize("mutation", ["metadata", "storage"], ids=["metadata", "storage"])
    def should_map_post_admission_rebinding_without_dispatch_or_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: a valid admitted view whose live shape or storage changes afterward
        module = install_fake_route(monkeypatch)
        source = view([[1.0, 2.0], [3.0, 4.0]])
        tensor = torch_backend.logical_tensor(source)
        if mutation == "metadata":
            tensor.resize_(8)
        else:
            replacement = torch.empty((2, 2), dtype=torch.float32)
            tensor.set_(
                replacement.untyped_storage(),
                0,
                replacement.size(),
                replacement.stride(),
            )
        published = _capture_publications(monkeypatch)

        # When: conversion reauthenticates before reading descriptor-derived addresses
        error = capture_kernel_error(lambda: dtype_conversion(source, ElementDataType.FP32))

        # Then: both stale bindings map to the operator view code with no side effect
        assert error.code is KernelErrorCode.UNSUPPORTED_VIEW
        assert module._clear_flag_kernel.grids == []
        assert module._dtype_conversion_kernel.grids == []
        assert published == []


@pytest.mark.parametrize(
    "view_class", tuple(TensorViewClass), ids=["contiguous", "permuted", "offset", "strided"]
)
@pytest.mark.parametrize(
    ("source_dtype", "destination_dtype"),
    _ROUTES,
    ids=["fp32_fp32", "fp32_bf16", "bf16_bf16", "bf16_fp32"],
)
class WhenEveryDTypeConversionLayoutAndRouteIsAdmitted:
    def should_publish_one_fresh_canonical_direct_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        view_class: TensorViewClass,
        source_dtype: torch.dtype,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one selected layout class and one selected retained conversion route
        module = install_fake_route(monkeypatch)
        source = layout_view(
            [float(index) for index in range(30)],
            (2, 3, 5),
            view_class,
            dtype=source_dtype,
            device=torch.device("cpu"),
        )

        # When: the fake device boundary completes private conversion successfully
        converted = dtype_conversion(source, destination_dtype)

        # Then: route observations, fresh ownership, canonical layout, and grid are exact
        assert converted.result.descriptor.shape_dimensions == (2, 3, 5)
        assert converted.result.descriptor.element_dtype is destination_dtype
        assert converted.result.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert converted.result.descriptor.storage_identity != source.descriptor.storage_identity
        assert converted.source_view_class is view_class
        assert converted.source_dtype is source.descriptor.element_dtype
        assert converted.destination_dtype is destination_dtype
        assert converted.execution_disposition == DIRECT_EXECUTION
        assert converted.materialization_record_count == 0
        assert module._dtype_conversion_kernel.grids == [(1,)]


@pytest.mark.parametrize(
    "rank",
    range(9),
    ids=["rank0", "rank1", "rank2", "rank3", "rank4", "rank5", "rank6", "rank7", "rank8"],
)
class WhenEveryAdmittedDTypeConversionRankReachesTheKernel:
    def should_bind_rank_zero_metadata_and_preserve_shape(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rank: int,
    ) -> None:
        # Given: canonical storage at one exact rank from zero through eight
        module = install_fake_route(monkeypatch)
        shape = () if rank == 0 else (1,) * (rank - 1) + (3,)
        values: object = 2.0 if rank == 0 else [1.0, 2.0, 3.0]
        source = contiguous_view(values, shape)

        # When: generic logical addressing receives the exact descriptor rank
        converted = dtype_conversion(source, ElementDataType.FP32)

        # Then: shape is preserved and rank zero still owns a valid ignored metadata binding
        arguments, keywords = module.calls[-1]
        metadata = arguments[3]
        assert isinstance(metadata, torch.Tensor)
        assert metadata.numel() == (1 if rank == 0 else 2 * rank)
        assert arguments[7] == rank
        assert keywords["block_size"] == launch.POINTWISE_BLOCK_SIZE
        assert converted.result.descriptor.shape_dimensions == shape


class WhenDTypeConversionFailsBehindItsPrivateBoundary:
    @pytest.mark.parametrize(
        ("module", "expected"),
        [
            pytest.param(
                FakeDTypeConversionModule(nonfinite=True),
                KernelErrorCode.NONFINITE,
                id="nonfinite",
            ),
            pytest.param(
                FakeDTypeConversionModule(fail=True),
                KernelErrorCode.KERNEL_EXECUTION_FAILED,
                id="execution_failure",
            ),
        ],
    )
    def should_publish_no_partial_result(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module: FakeDTypeConversionModule,
        expected: KernelErrorCode,
    ) -> None:
        # Given: a private kernel result that reports failure before publication
        install_fake_route(monkeypatch, module)
        published = _capture_publications(monkeypatch)

        # When: conversion reaches the strict or execution barrier
        error = capture_kernel_error(lambda: dtype_conversion(view([1.0]), ElementDataType.FP32))

        # Then: only the stable typed failure crosses the public boundary
        assert error.code is expected
        assert published == []

    def should_translate_private_allocation_failure_before_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid route whose first private result allocation fails
        module = install_fake_route(monkeypatch)
        monkeypatch.setattr(
            torch_backend,
            "allocate_tensor",
            lambda *_arguments: (_ for _ in ()).throw(RuntimeError("synthetic OOM")),
        )

        # When: conversion prepares its unpublished launch storage
        error = capture_kernel_error(lambda: dtype_conversion(view([1.0]), ElementDataType.FP32))

        # Then: allocation has a stable identity and no kernel dispatch occurs
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert module._clear_flag_kernel.grids == []


class WhenDTypeConversionPlansItsGenericExtent:
    def should_accept_rank_zero_and_the_maximum_governed_product(self) -> None:
        # Given: scalar shape_S and the exact unsigned-64 boundary product
        # When: both extents resolve without framework allocation
        scalar_extent = support.require_extent(())
        maximum_extent = support.require_extent((MAXIMUM_UNSIGNED_64, 1))

        # Then: both values retain the exact unsigned extent
        assert scalar_extent == 1
        assert maximum_extent == MAXIMUM_UNSIGNED_64

    def should_refuse_unsigned_64_product_overflow(self) -> None:
        # Given: two individually valid dimensions whose product exceeds unsigned-64
        # When: generic output extent is resolved
        error = capture_kernel_error(lambda: support.require_extent((1 << 63, 2)))

        # Then: allocation and dispatch cannot observe a wrapped count
        assert error.code is KernelErrorCode.EXTENT_OVERFLOW
