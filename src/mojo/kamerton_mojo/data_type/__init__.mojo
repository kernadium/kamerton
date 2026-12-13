"""Closed element-data-type and direct-conversion concern."""

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.data_type.errors import DataTypeError
from kamerton_mojo.data_type.scalar_conversion import convert_scalar
from kamerton_mojo.data_type.finite_values import validate_finite
from kamerton_mojo.data_type.storage_identity import (
    RetainedStorageIdentity,
    StorageIdentity,
)
from kamerton_mojo.data_type.tensor_conversion import (
    convert_tensor,
    TensorConversionResult,
)
from kamerton_mojo.data_type.tensor_extent import (
    checked_add_u64,
    checked_multiply_u64,
)
from kamerton_mojo.data_type.tensor_view import (
    canonical_row_major_strides,
    identity_layout_transform,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)
