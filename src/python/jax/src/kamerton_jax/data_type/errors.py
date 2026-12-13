"""Typed refusals for the JAX data-type facade."""

from enum import StrEnum

from .element_data_type import ElementDataType


class DataTypeErrorCode(StrEnum):
    """Stable identities for dtype conversion and finite-validation refusal."""

    INVALID_VALUE = "invalid_value"
    UNSUPPORTED_SOURCE_DTYPE = "unsupported_source_dtype"
    UNSUPPORTED_DESTINATION_DTYPE = "unsupported_destination_dtype"
    UNSUPPORTED_VIEW = "unsupported_view"
    ROCM_DEVICE_REQUIRED = "rocm_device_required"
    CPU_DEVICE_REQUIRED = "cpu_device_required"
    NONFINITE = "nonfinite"
    EXECUTION_FAILED = "execution_failed"
    OUTPUT_AUTHENTICATION_FAILED = "output_authentication_failed"


class DataTypeError(RuntimeError):
    """One dtype operation refused before publishing a partial result."""

    def __init__(
        self,
        code: DataTypeErrorCode,
        message: str,
        element_dtype: ElementDataType | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.element_dtype = element_dtype
