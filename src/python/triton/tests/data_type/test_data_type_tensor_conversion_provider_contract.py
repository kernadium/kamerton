"""Given/When/Then refusals of provider destinations at the tensor-conversion facade.

The conversion provider is the backend boundary behind an authenticated binding, so each test
mints one real binding through provider admission around a small provider double and asserts
what the facade refuses to publish.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    DataTypeBindingAuthenticationError,
    DataTypeError,
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    convert_tensor,
)
from kamerton_triton.data_type.conversion_binding import (
    _admit_conversion_binding_result,
    _ConversionBinding,
    _ConversionBindingResult,
    _issue_conversion_provider_capability,
    _resolved_conversion_route_identity,
)
from kamerton_triton.runner.data_type_binding import derive_conversion_request

_PROVIDER_IDENTITY = "kamerton_triton.torch"
_Provider = Callable[[TensorView, ElementDataType], object]


def _fp32_binding(provider: _Provider) -> object:
    """Mint one authenticated fp64-to-fp32 binding whose provider is the given double."""

    request = derive_conversion_request(ElementDataType.FP64, ElementDataType.FP32)
    result = _ConversionBindingResult(
        request,
        _PROVIDER_IDENTITY,
        _resolved_conversion_route_identity(ElementDataType.FP32),
        _issue_conversion_provider_capability(provider),
    )
    resolution = _admit_conversion_binding_result(request, _PROVIDER_IDENTITY, result)
    assert resolution.value is not None
    return resolution.value.opaque_zero_identity_conversion_binding


def _source(dtype: torch.dtype) -> TensorView:
    return torch_backend.admit_tensor(
        torch.zeros((2, 3), dtype=dtype),
        NormalizedLayoutTransform.identity(2),
    )


def _fresh(shape: tuple[int, ...], dtype: torch.dtype) -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.zeros(shape, dtype=dtype))


def _no_destination(_source: TensorView, _destination: ElementDataType) -> object:
    return None


def _fp64_destination(source: TensorView, _destination: ElementDataType) -> object:
    return _fresh(source.descriptor.shape_dimensions, torch.float64)


def _transposed_shape_destination(source: TensorView, _destination: ElementDataType) -> object:
    return _fresh(tuple(reversed(source.descriptor.shape_dimensions)), torch.float32)


def _offset_storage_destination(_source: TensorView, _destination: ElementDataType) -> object:
    offset_tensor = torch.zeros(7, dtype=torch.float32)[1:].reshape(2, 3)
    return torch_backend.admit_tensor(offset_tensor, NormalizedLayoutTransform.identity(2))


def _borrowed_source(source: TensorView, _destination: ElementDataType) -> object:
    return source


class WhenTheProviderReturnsAnUnpublishableDestination:
    @pytest.mark.parametrize(
        ("source_dtype", "provider", "error_type", "error_dtype", "message"),
        (
            pytest.param(
                torch.float64,
                _no_destination,
                DataTypeError,
                ElementDataType.FP32,
                "tensor-conversion provider returned no exact TensorView destination",
                id="no-destination",
            ),
            pytest.param(
                torch.float64,
                _fp64_destination,
                DataTypeBindingAuthenticationError,
                None,
                "tensor-conversion destination dtype does not match authenticated authority",
                id="fp64-destination",
            ),
            pytest.param(
                torch.float64,
                _transposed_shape_destination,
                DataTypeError,
                ElementDataType.FP32,
                "tensor-conversion destination shape differs from the source",
                id="transposed-shape-destination",
            ),
            pytest.param(
                torch.float64,
                _offset_storage_destination,
                DataTypeError,
                ElementDataType.FP32,
                "tensor-conversion destination is not fresh canonical storage",
                id="offset-storage-destination",
            ),
            pytest.param(
                torch.float32,
                _borrowed_source,
                DataTypeError,
                ElementDataType.FP32,
                "tensor-conversion destination aliases the borrowed source",
                id="borrowed-source-destination",
            ),
        ),
    )
    def should_refuse_to_publish_the_destination(
        self,
        source_dtype: torch.dtype,
        provider: _Provider,
        error_type: type[ValueError],
        error_dtype: ElementDataType | None,
        message: str,
    ) -> None:
        # Given: an admitted [2, 3] source and an fp32 route whose provider misbehaves once
        source = _source(source_dtype)
        binding = _fp32_binding(provider)

        # When: the facade converts the source
        with pytest.raises(error_type) as error:
            convert_tensor(source, binding)

        # Then: the destination is refused with its exact type, dtype identity, and reason
        assert type(error.value) is error_type
        assert getattr(error.value, "element_data_type", None) is error_dtype
        assert str(error.value) == message


class WhenTheConversionSourceOrBindingIsNotAdmitted:
    def should_refuse_a_raw_framework_source_before_the_provider_runs(self) -> None:
        # Given: an authenticated fp32 route whose provider records calls, and a raw fp64 tensor
        calls: list[TensorView] = []

        def recording_provider(source: TensorView, _destination: ElementDataType) -> object:
            calls.append(source)
            return source

        binding = _fp32_binding(recording_provider)
        raw_source = cast("TensorView", torch.zeros((2, 3), dtype=torch.float64))

        # When: the facade converts the raw tensor
        with pytest.raises(DataTypeError) as error:
            convert_tensor(raw_source, binding)

        # Then: the fp64 source refusal precedes any provider dispatch
        assert str(error.value) == "tensor conversion requires one exact admitted TensorView source"
        assert error.value.element_data_type is ElementDataType.FP64
        assert calls == []

    def should_refuse_an_exact_type_binding_that_admission_never_registered(self) -> None:
        # Given: an admitted fp64 source and a conversion binding that bypassed admission
        source = _source(torch.float64)
        forged = _ConversionBinding.__new__(_ConversionBinding)

        # When: the facade converts under the forged binding
        with pytest.raises(DataTypeBindingAuthenticationError) as error:
            convert_tensor(source, forged)

        # Then: the unregistered binding is refused as forged
        assert str(error.value) == "conversion binding is forged or unauthenticated"
