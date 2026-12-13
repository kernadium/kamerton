"""Closed element data types and direct scalar conversions."""

from kamerton_python_shared.data_type.storage import TensorViewClass

from .element_data_type import ElementDataType
from .errors import DataTypeBindingAuthenticationError, DataTypeError, NonFiniteError
from .finite import validate_finite
from .layout import (
    NormalizedLayoutTransform,
    TensorViewError,
    TensorViewErrorCode,
)
from .scalar_conversion import convert_scalar
from .tensor_conversion import TensorConversionResult, convert_tensor
from .tensor_view import StorageIdentity, TensorView, TensorViewDescriptor

__all__ = [
    "DataTypeBindingAuthenticationError",
    "DataTypeError",
    "ElementDataType",
    "NonFiniteError",
    "NormalizedLayoutTransform",
    "StorageIdentity",
    "TensorConversionResult",
    "TensorView",
    "TensorViewClass",
    "TensorViewDescriptor",
    "TensorViewError",
    "TensorViewErrorCode",
    "convert_scalar",
    "convert_tensor",
    "validate_finite",
]
