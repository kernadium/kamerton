"""Data-type concern: lazy public exports; binary32 imports no NumPy parent machinery."""

import importlib
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from .bfloat16 import bfloat16_bits_from_float64, float64_from_bfloat16_bits
    from .errors import DataTypeError
    from .numpy_tensor_view import NumPyTensorView, admit_numpy_tensor_view
    from .tensor import (
        CANONICAL_NUMERICS_ID,
        ClassTensor,
        Float64Tensor,
        FloatTensor,
        NumericMode,
        ParameterMap,
        Target,
        immutable_float64_tensor,
        immutable_float_tensor,
        require_finite,
        require_numeric_mode,
        require_tensor,
        store_float_tensor,
    )
    from .tensor_view import (
        ElementDType,
        NormalizedLayoutTransform,
        StorageIdentity,
        TensorView,
        TensorViewClass,
        canonical_row_major_strides,
        checked_byte_count,
        classify_tensor_view,
        identity_transform,
    )
    from .tensor_view_materialization import (
        MaterializationPermissionAuthority,
        MaterializationReason,
        MaterializationRecordDigestAuthority,
        MaterializedTensorView,
        TensorMaterializationRecord,
        TensorMaterializationRecordFields,
        TensorMaterializationRequest,
        materialize_tensor_view,
    )

__all__ = [
    "CANONICAL_NUMERICS_ID",
    "ClassTensor",
    "DataTypeError",
    "ElementDType",
    "Float64Tensor",
    "FloatTensor",
    "MaterializationPermissionAuthority",
    "MaterializationReason",
    "MaterializationRecordDigestAuthority",
    "MaterializedTensorView",
    "NormalizedLayoutTransform",
    "NumPyTensorView",
    "NumericMode",
    "ParameterMap",
    "StorageIdentity",
    "Target",
    "TensorMaterializationRecord",
    "TensorMaterializationRecordFields",
    "TensorMaterializationRequest",
    "TensorView",
    "TensorViewClass",
    "admit_numpy_tensor_view",
    "bfloat16_bits_from_float64",
    "canonical_row_major_strides",
    "checked_byte_count",
    "classify_tensor_view",
    "float64_from_bfloat16_bits",
    "identity_transform",
    "immutable_float64_tensor",
    "immutable_float_tensor",
    "materialize_tensor_view",
    "require_finite",
    "require_numeric_mode",
    "require_tensor",
    "store_float_tensor",
]

_EXPORT_MODULES = {
    "CANONICAL_NUMERICS_ID": "tensor",
    "ClassTensor": "tensor",
    "DataTypeError": "errors",
    "ElementDType": "tensor_view",
    "Float64Tensor": "tensor",
    "FloatTensor": "tensor",
    "MaterializationPermissionAuthority": "tensor_view_materialization",
    "MaterializationReason": "tensor_view_materialization",
    "MaterializationRecordDigestAuthority": "tensor_view_materialization",
    "MaterializedTensorView": "tensor_view_materialization",
    "NormalizedLayoutTransform": "tensor_view",
    "NumPyTensorView": "numpy_tensor_view",
    "NumericMode": "tensor",
    "ParameterMap": "tensor",
    "StorageIdentity": "tensor_view",
    "Target": "tensor",
    "TensorMaterializationRecord": "tensor_view_materialization",
    "TensorMaterializationRecordFields": "tensor_view_materialization",
    "TensorMaterializationRequest": "tensor_view_materialization",
    "TensorView": "tensor_view",
    "TensorViewClass": "tensor_view",
    "admit_numpy_tensor_view": "numpy_tensor_view",
    "bfloat16_bits_from_float64": "bfloat16",
    "canonical_row_major_strides": "tensor_view",
    "checked_byte_count": "tensor_view",
    "classify_tensor_view": "tensor_view",
    "float64_from_bfloat16_bits": "bfloat16",
    "identity_transform": "tensor_view",
    "immutable_float64_tensor": "tensor",
    "immutable_float_tensor": "tensor",
    "materialize_tensor_view": "tensor_view_materialization",
    "require_finite": "tensor",
    "require_numeric_mode": "tensor",
    "require_tensor": "tensor",
    "store_float_tensor": "tensor",
}


def __getattr__(name: str) -> object:
    """Resolve only the closed existing public surface, without eager numerical imports."""
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    # Literal branches keep the approved closed table visible to existing source scanners.
    if module == "bfloat16":
        return cast(
            object, getattr(importlib.import_module("kamerton_canonical.data_type.bfloat16"), name)
        )
    if module == "errors":
        return cast(
            object, getattr(importlib.import_module("kamerton_canonical.data_type.errors"), name)
        )
    if module == "numpy_tensor_view":
        return cast(
            object,
            getattr(
                importlib.import_module("kamerton_canonical.data_type.numpy_tensor_view"), name
            ),
        )
    if module == "tensor":
        return cast(
            object, getattr(importlib.import_module("kamerton_canonical.data_type.tensor"), name)
        )
    if module == "tensor_view":
        return cast(
            object,
            getattr(importlib.import_module("kamerton_canonical.data_type.tensor_view"), name),
        )
    if module == "tensor_view_materialization":
        return cast(
            object,
            getattr(
                importlib.import_module("kamerton_canonical.data_type.tensor_view_materialization"),
                name,
            ),
        )
    raise AttributeError(f"unlisted export owner: {module!r}")


def __dir__() -> list[str]:
    """Expose the same complete public export roster without loading its implementations."""
    return sorted(__all__)
