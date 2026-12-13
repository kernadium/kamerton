"""Direct authenticated tensor conversion through a backend-owned provider."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_python_shared.data_type.storage import TensorViewClass

from .conversion_binding import (
    ResolvedConversionRouteIdentity,
    _authenticate_conversion_binding,
)
from .element_data_type import ElementDataType
from .errors import DataTypeBindingAuthenticationError, DataTypeError
from .tensor_view import TensorView


@dataclass(frozen=True, slots=True)
class TensorConversionResult:
    """Complete atomic result of one direct authenticated tensor conversion."""

    destination: TensorView
    executed_route_disclosure: ResolvedConversionRouteIdentity
    materialization_records: tuple[()]


def convert_tensor(source: TensorView, binding: object) -> TensorConversionResult:
    """Convert one fp64 view into fresh canonical fp32 or bfloat16 storage."""

    authority = _authenticate_conversion_binding(binding)
    if type(source) is not TensorView:
        raise DataTypeError(
            "tensor conversion requires one exact admitted TensorView source",
            ElementDataType.FP64,
        )
    destination = authority.tensor_converter(source, authority.destination_dtype)
    _authenticate_destination(source, destination, authority.destination_dtype)
    return TensorConversionResult(
        destination,
        authority.resolved_route_identity,
        (),
    )


def _authenticate_destination(
    source: TensorView,
    destination: object,
    expected_dtype: ElementDataType,
) -> None:
    if type(destination) is not TensorView:
        raise DataTypeError(
            "tensor-conversion provider returned no exact TensorView destination",
            expected_dtype,
        )
    descriptor = destination.descriptor
    if descriptor.element_dtype is not expected_dtype:
        raise DataTypeBindingAuthenticationError(
            "tensor-conversion destination dtype does not match authenticated authority"
        )
    if descriptor.shape_dimensions != source.descriptor.shape_dimensions:
        raise DataTypeError(
            "tensor-conversion destination shape differs from the source",
            expected_dtype,
        )
    if destination.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        raise DataTypeError(
            "tensor-conversion destination is not fresh canonical storage",
            expected_dtype,
        )
    if descriptor.storage_identity == source.descriptor.storage_identity:
        raise DataTypeError(
            "tensor-conversion destination aliases the borrowed source",
            expected_dtype,
        )
