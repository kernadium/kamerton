"""Given/When/Then public-boundary tests for dtypes tensor conversion."""

from __future__ import annotations

import importlib.util
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    DataTypeError,
    ElementDataType,
    NonFiniteError,
    TensorConversionResult,
    TensorView,
    TensorViewClass,
    convert_scalar,
    convert_tensor,
)
from kamerton_triton.kernels import _launch_support as launch
from kamerton_triton.kernels import dtype_conversion
from tests.data_type.tensor_conversion_test_support import (
    FakeTensorConversionModule,
    authenticated_conversion_binding,
    install_fake_route,
)
from tests.kernels.dtype_conversion.dtype_conversion_test_support import contiguous_view
from tests.kernels.kernel_view_test_support import every_view_class, layout_view, logical_bits, view


def _capture_publications(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    published: list[object] = []
    original = torch_backend.admit_contiguous_tensor

    def publish(tensor: object) -> TensorView:
        published.append(tensor)
        return original(tensor)

    monkeypatch.setattr(torch_backend, "admit_contiguous_tensor", publish)
    return published


class WhenTensorConversionFacadeIdentityIsInspected:
    def should_remain_distinct_from_the_logical_kernel_operation(self) -> None:
        # Given: ARCH-001 lists dtypes.convert_tensor and kernels.dtype_conversion separately
        dtypes_operation: object = convert_tensor
        kernel_operation: object = dtype_conversion

        # When: both idiomatic Python facade callables are compared
        operations = (dtypes_operation, kernel_operation)

        # Then: shared device utilities never collapse the two-operation denominator
        assert operations[0] is not operations[1]


@every_view_class
@pytest.mark.parametrize(
    "destination_dtype",
    (
        pytest.param(ElementDataType.FP32, id="fp64_to_fp32_direct"),
        pytest.param(ElementDataType.BF16, id="fp64_to_bf16_direct"),
    ),
)
class WhenEveryTensorConversionLayoutAndRouteIsAdmitted:
    def should_publish_exact_fresh_canonical_storage_without_materialization(
        self,
        monkeypatch: pytest.MonkeyPatch,
        view_class: TensorViewClass,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one fp64 source in a selected LAYOUT-001 class and direct route authority
        module = install_fake_route(monkeypatch)
        values = [((index * 19) % 37 - 18) / 11.0 for index in range(30)]
        source = layout_view(
            values,
            (2, 3, 5),
            view_class,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        source_bits = tuple(torch_backend.iter_tensor_payload_bits(source))
        binding = authenticated_conversion_binding(destination_dtype)
        # When: the authenticated provider traverses descriptor addresses directly
        result = convert_tensor(source, binding)

        # Then: exact direct bits and the complete empty materialization disclosure publish
        assert logical_bits(result.destination) == [
            convert_scalar(bits, destination_dtype) for bits in source_bits
        ]
        assert result.destination.descriptor.shape_dimensions == (2, 3, 5)
        assert result.destination.descriptor.element_dtype is destination_dtype
        assert result.destination.view_class is (TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR)
        assert result.destination.descriptor.storage_identity != (
            source.descriptor.storage_identity
        )
        assert result.executed_route_disclosure.route_identity.destination_dtype is (
            destination_dtype
        )
        assert result.materialization_records == ()
        assert tuple(torch_backend.iter_tensor_payload_bits(source)) == source_bits
        assert tuple(result.__dataclass_fields__) == (
            "destination",
            "executed_route_disclosure",
            "materialization_records",
        )
        assert len(module.calls) == 1

    def should_allocate_distinct_storage_for_repeated_calls(
        self,
        monkeypatch: pytest.MonkeyPatch,
        view_class: TensorViewClass,
        destination_dtype: ElementDataType,
    ) -> None:
        # Given: one retained source and reusable authenticated route authority
        install_fake_route(monkeypatch)
        source = layout_view(
            [float(index) for index in range(30)],
            (2, 3, 5),
            view_class,
            dtype=torch.float64,
            device=torch.device("cpu"),
        )
        binding = authenticated_conversion_binding(destination_dtype)

        # When: two complete conversions remain live together
        first = convert_tensor(source, binding)
        second = convert_tensor(source, binding)

        # Then: neither destination aliases the source or its sibling result
        assert first.destination.descriptor.storage_identity != (
            second.destination.descriptor.storage_identity
        )
        assert first.destination.descriptor.storage_identity != source.descriptor.storage_identity


@pytest.mark.parametrize(
    "rank",
    (
        pytest.param(0, id="0"),
        pytest.param(1, id="1"),
        pytest.param(2, id="2"),
        pytest.param(3, id="3"),
        pytest.param(4, id="4"),
        pytest.param(5, id="5"),
        pytest.param(6, id="6"),
        pytest.param(7, id="7"),
        pytest.param(8, id="8"),
    ),
)
class WhenEveryTensorConversionRankReachesTheProvider:
    def should_preserve_rank_and_shape_in_fresh_storage(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rank: int,
    ) -> None:
        # Given: a canonical fp64 source at one exact admitted rank from zero through eight
        module = install_fake_route(monkeypatch)
        shape = () if rank == 0 else (1,) * (rank - 1) + (3,)
        values: object = 1.25 if rank == 0 else [1.25, -2.5, 3.75]
        source = contiguous_view(values, shape, dtype=torch.float64)
        binding = authenticated_conversion_binding(ElementDataType.FP32)

        # When: generic logical indexing executes the direct tensor route
        result = convert_tensor(source, binding)

        # Then: rank-zero metadata remains safe and all other exact ranks are unchanged
        arguments, keywords = module.calls[-1]
        metadata = arguments[3]
        assert isinstance(metadata, torch.Tensor)
        assert metadata.numel() == (1 if rank == 0 else 2 * rank)
        assert arguments[7] == rank
        assert keywords["block_size"] == launch.POINTWISE_BLOCK_SIZE
        assert result.destination.descriptor.shape_dimensions == shape


class WhenTensorConversionAuthenticatesItsSource:
    @pytest.mark.parametrize(
        "mutation",
        (
            pytest.param("metadata", id="metadata"),
            pytest.param("storage", id="storage"),
        ),
    )
    def should_refuse_post_admission_rebinding_without_dispatch_or_publication(
        self,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: one admitted fp64 view whose live metadata or allocation changes afterward
        module = install_fake_route(monkeypatch)
        source = view([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float64)
        tensor = torch_backend.logical_tensor(source)
        if mutation == "metadata":
            tensor.resize_(8)
        else:
            replacement = torch.empty((2, 2), dtype=torch.float64)
            tensor.set_(
                replacement.untyped_storage(),
                0,
                replacement.size(),
                replacement.stride(),
            )
        binding = authenticated_conversion_binding(ElementDataType.FP32)
        published = _capture_publications(monkeypatch)

        # When: the provider reauthenticates before descriptor-derived addressing
        def convert() -> object:
            return convert_tensor(source, binding)

        # Then: no kernel launch or ordinary result publication occurs
        with pytest.raises(DataTypeError, match="no longer matches"):
            convert()
        assert module._clear_flag_kernel.grids == []
        assert module._tensor_conversion_kernel.grids == []
        assert published == []

    def should_refuse_source_dtype_substitution_before_provider_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid fp64-to-fp32 authority paired with fp32 source storage
        module = install_fake_route(monkeypatch)
        source = view([1.0], dtype=torch.float32)
        binding = authenticated_conversion_binding(ElementDataType.FP32)

        # When: the public dtypes operation compares source dtype to authority
        def convert() -> object:
            return convert_tensor(source, binding)

        # Then: route substitution is authentication failure with no device dispatch
        with pytest.raises(DataTypeBindingAuthenticationError, match="source dtype"):
            convert()
        assert module._clear_flag_kernel.grids == []
        assert module._tensor_conversion_kernel.grids == []

    def should_authenticate_binding_before_inspecting_the_source(self) -> None:
        # Given: both a missing binding and a non-TensorView source
        invalid_source = cast(TensorView, object())

        # When: conversion resolves opaque authority before any source descriptor
        def convert() -> object:
            return convert_tensor(invalid_source, object())

        # Then: binding authentication has stable precedence
        with pytest.raises(DataTypeBindingAuthenticationError, match="conversion binding"):
            convert()


class WhenTensorConversionRequiresProjectOwnedDeviceExecution:
    def should_refuse_cpu_and_framework_autograd_routes(self) -> None:
        # Given: ordinary CPU fp64 storage and CPU storage requesting Torch autograd
        binding = authenticated_conversion_binding(ElementDataType.FP32)
        cpu_source = view([1.0], dtype=torch.float64)
        autograd_source = view([1.0], dtype=torch.float64, requires_grad=True)

        # When: both otherwise valid routes reach the provider boundary
        def convert_cpu() -> object:
            return convert_tensor(cpu_source, binding)

        def convert_autograd() -> object:
            return convert_tensor(autograd_source, binding)

        # Then: neither CPU numerics nor framework differentiation substitutes for Triton
        with pytest.raises(DataTypeError, match="executable CUDA/ROCm"):
            convert_cpu()
        with pytest.raises(DataTypeError, match="autograd"):
            convert_autograd()

    def should_refuse_an_absent_triton_runtime(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetic executable device storage but no discoverable Triton runtime
        source = view([1.0], dtype=torch.float64)
        binding = authenticated_conversion_binding(ElementDataType.FP32)
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)

        # When: the provider resolves its shared project-owned conversion IR
        def convert() -> object:
            return convert_tensor(source, binding)

        # Then: runtime absence becomes a typed dtypes refusal without host fallback
        with pytest.raises(DataTypeError, match="runtime is unavailable"):
            convert()


class WhenTensorConversionFailsBehindItsPrivateBarrier:
    @pytest.mark.parametrize(
        ("module", "error_type"),
        (
            pytest.param(
                FakeTensorConversionModule(nonfinite=True),
                NonFiniteError,
                id="nonfinite",
            ),
            pytest.param(
                FakeTensorConversionModule(fail=True),
                DataTypeError,
                id="kernel_execution",
            ),
        ),
    )
    def should_expose_no_partial_destination(
        self,
        monkeypatch: pytest.MonkeyPatch,
        module: FakeTensorConversionModule,
        error_type: type[DataTypeError],
    ) -> None:
        # Given: a private provider route that fails after output allocation
        install_fake_route(monkeypatch, module)
        source = view([1.0, 2.0, 3.0], dtype=torch.float64)
        binding = authenticated_conversion_binding(ElementDataType.BF16)
        published = _capture_publications(monkeypatch)
        exposed: TensorConversionResult | None = None

        # When: conversion reaches its non-finite or execution barrier
        def convert() -> None:
            nonlocal exposed
            exposed = convert_tensor(source, binding)

        # Then: no TensorView escapes and no private buffer is ordinarily published
        with pytest.raises(error_type) as captured:
            convert()
        if error_type is NonFiniteError:
            assert str(captured.value) == "tensor conversion produced or consumed a nonfinite value"
            assert captured.value.element_data_type is ElementDataType.BF16
        assert exposed is None
        assert published == []
