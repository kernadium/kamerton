"""Data-type-owned failures for scalar, tensor, and binding boundaries."""

from __future__ import annotations

from .element_data_type import ElementDataType


class DataTypeError(ValueError):
    """Refuse one malformed value while retaining its semantic dtype identity."""

    def __init__(self, message: str, element_data_type: ElementDataType) -> None:
        super().__init__(message)
        self.element_data_type = element_data_type


class DataTypeBindingAuthenticationError(ValueError):
    """Refuse missing, forged, partial, or mismatched binding evidence."""


class NonFiniteError(DataTypeError):
    """Refuse one exact NaN or infinity without exposing partial output."""
