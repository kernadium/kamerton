"""Authenticated public tensor conversion and finite-validation operations."""

from __future__ import annotations

import math
from dataclasses import dataclass

from kamerton_python_shared.data_type.storage import TensorViewClass

from .element_data_type import ElementDataType
from .errors import DataTypeError, DataTypeErrorCode
from .scalar_conversion import _require_destination, _route_identifier
from .tensor_view import TensorView, _borrow_data_type_operation_port


@dataclass(frozen=True, slots=True)
class TensorConversionResult:
    """One fresh conversion result and its exact direct-route disclosure."""

    destination: TensorView
    route_identifier: str
    source_dtype: ElementDataType
    destination_dtype: ElementDataType

    @property
    def materialization_record_count(self) -> int:
        return 0


def _require_source(source: object) -> TensorView:
    if type(source) is not TensorView:
        raise DataTypeError(
            DataTypeErrorCode.INVALID_VALUE,
            "tensor conversion source must be an exact admitted TensorView",
        )
    if source.descriptor.element_dtype is not ElementDataType.FP64:
        raise DataTypeError(
            DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE,
            "tensor conversion source must use fp64 storage",
            source.descriptor.element_dtype,
        )
    return source


def _authenticate_destination(
    source: TensorView,
    destination: object,
    destination_dtype: ElementDataType,
) -> TensorView:
    if type(destination) is not TensorView:
        raise DataTypeError(
            DataTypeErrorCode.OUTPUT_AUTHENTICATION_FAILED,
            "tensor conversion returned no exact TensorView",
            destination_dtype,
        )
    descriptor = destination.descriptor
    if (
        descriptor.element_dtype is not destination_dtype
        or descriptor.shape_dimensions != source.descriptor.shape_dimensions
        or destination.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or descriptor.storage_identity == source.descriptor.storage_identity
    ):
        raise DataTypeError(
            DataTypeErrorCode.OUTPUT_AUTHENTICATION_FAILED,
            "tensor conversion result is not fresh canonical requested storage",
            destination_dtype,
        )
    return destination


def convert_tensor(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> TensorConversionResult:
    """Convert one borrowed fp64 device view into fresh fp32 or bfloat16 storage."""

    destination_dtype = _require_destination(destination_dtype)
    source = _require_source(source)
    operation_port = _borrow_data_type_operation_port(source)
    destination = _authenticate_destination(
        source,
        operation_port.convert_tensor(source, destination_dtype),
        destination_dtype,
    )
    return TensorConversionResult(
        destination=destination,
        route_identifier=_route_identifier(destination_dtype),
        source_dtype=ElementDataType.FP64,
        destination_dtype=destination_dtype,
    )


def validate_finite(value: object) -> None:
    """Validate one exact host binary64 scalar or authenticated device TensorView."""

    if type(value) is float:
        if not math.isfinite(value):
            raise DataTypeError(
                DataTypeErrorCode.NONFINITE,
                "fp64 scalar must be finite",
                ElementDataType.FP64,
            )
        return
    if type(value) is not TensorView:
        raise DataTypeError(
            DataTypeErrorCode.INVALID_VALUE,
            "finite validation requires an exact binary64 scalar or TensorView",
        )
    element_dtype = value.descriptor.element_dtype
    if element_dtype is ElementDataType.FP16:
        raise DataTypeError(
            DataTypeErrorCode.UNSUPPORTED_SOURCE_DTYPE,
            "fp16 finite validation remains a representation-only refusal",
            element_dtype,
        )
    _borrow_data_type_operation_port(value).validate_finite(value)


__all__ = ["TensorConversionResult", "convert_tensor", "validate_finite"]
