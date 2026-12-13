"""Canonical tensor types and checked GRAPH-001 numeric boundaries."""

from typing import Final, Literal, cast, overload

import numpy as np
from numpy.typing import NDArray

from .bfloat16 import _bfloat16_bits_from_float64_ties_odd, bfloat16_bits_from_float64
from .errors import DataTypeError
from .numpy_tensor_view import admit_numpy_tensor_view
from .tensor_view import ElementDType

CANONICAL_NUMERICS_ID: Final = "canonical_r32_pinned_numpy_2_5_5_v1"

type FloatTensor = NDArray[np.float32]
type Float64Tensor = NDArray[np.float64]
type ClassTensor = NDArray[np.uint32]
type ParameterMap = dict[str, FloatTensor]
type Target = FloatTensor | ClassTensor
type NumericMode = Literal["fp32", "bf16"]

_NUMERIC_MODES: Final = frozenset(("fp32", "bf16"))


def _as_f32(value: NDArray[np.generic]) -> FloatTensor:
    return np.asarray(value, dtype=np.float32)


def immutable_float_tensor(value: FloatTensor) -> FloatTensor:
    """Return an immutable, bytes-backed binary32 snapshot with no writable alias."""

    source = np.asarray(value, dtype=np.float32)
    return np.frombuffer(source.tobytes(order="C"), dtype=np.float32).reshape(source.shape)


def immutable_float64_tensor(value: Float64Tensor) -> Float64Tensor:
    """Return an immutable, bytes-backed binary64 snapshot with no writable alias."""

    source = np.asarray(value, dtype=np.float64)
    return np.frombuffer(source.tobytes(order="C"), dtype=np.float64).reshape(source.shape)


def require_numeric_mode(value: object) -> NumericMode:
    """Return one implemented NUMERICS-001 mode or refuse silent substitution."""

    if not isinstance(value, str) or value not in _NUMERIC_MODES:
        raise DataTypeError("numeric_mode must be exactly fp32 or bf16")
    return cast(NumericMode, value)


def _store_float_tensor(
    value: Float64Tensor,
    numeric_mode: NumericMode,
    *,
    tie_to_odd: bool,
) -> FloatTensor:
    checked_mode = require_numeric_mode(numeric_mode)
    if type(tie_to_odd) is not bool:
        raise DataTypeError("tie_to_odd must be boolean")
    canonical_value = np.asarray(value, dtype=np.float64)
    if checked_mode == "fp32":
        if tie_to_odd:
            raise DataTypeError("tie_to_odd is only valid for bf16 stores")
        return _as_f32(canonical_value)
    converter = _bfloat16_bits_from_float64_ties_odd if tie_to_odd else bfloat16_bits_from_float64
    flattened = canonical_value.reshape(-1)
    bfloat16_bits = np.fromiter(
        (converter(float(element)) for element in flattened),
        dtype=np.uint16,
        count=flattened.size,
    )
    binary32_bits = bfloat16_bits.astype(np.uint32) << np.uint32(16)
    return cast(FloatTensor, binary32_bits.view(np.float32).reshape(canonical_value.shape))


def store_float_tensor(value: Float64Tensor, numeric_mode: NumericMode) -> FloatTensor:
    """Round one canonical binary64 operation result into its declared activation store.

    NumPy has no native bfloat16 dtype.  The bf16 path therefore keeps the physical values in a
    binary32 container after applying the exact direct binary64-to-bfloat16 RNE codec.  Every
    resulting binary32 payload has zero in its low sixteen bits; the separately bound numeric mode
    distinguishes that container from an fp32 store.
    """

    return _store_float_tensor(value, numeric_mode, tie_to_odd=False)


def _store_float_tensor_bf16_ties_odd(
    value: Float64Tensor, numeric_mode: NumericMode
) -> FloatTensor:
    """Round one TOL-001 variant ``T`` BF16 GEMM output store using ties-to-odd at exact ties."""

    return _store_float_tensor(value, numeric_mode, tie_to_odd=True)


@overload
def require_tensor(
    value: FloatTensor | ClassTensor,
    dtype: type[np.float32],
    shape: tuple[int, ...],
    role: str,
) -> FloatTensor: ...


@overload
def require_tensor(
    value: FloatTensor | ClassTensor,
    dtype: type[np.uint32],
    shape: tuple[int, ...],
    role: str,
) -> ClassTensor: ...


def require_tensor(
    value: FloatTensor | ClassTensor,
    dtype: type[np.float32] | type[np.uint32],
    shape: tuple[int, ...],
    role: str,
) -> FloatTensor | ClassTensor:
    """Return a GRAPH-001 tensor with the required dtype and shape or refuse any mismatch."""

    expected_dtype = np.dtype(dtype)
    if not isinstance(value, np.ndarray) or value.dtype != expected_dtype:
        raise DataTypeError(f"{role} must be a NumPy tensor with dtype {expected_dtype.name}")
    if value.shape != shape:
        raise DataTypeError(f"{role} has shape {value.shape}; expected {shape}")
    element_dtype = (
        ElementDType.BINARY32 if expected_dtype == np.dtype(np.float32) else ElementDType.UNSIGNED32
    )
    try:
        admit_numpy_tensor_view(value, element_dtype)
    except DataTypeError as error:
        raise DataTypeError(f"{role} has an invalid TensorView layout: {error}") from error
    return value


def require_finite(tensor: FloatTensor, role: str) -> None:
    """Accept a GRAPH-001 binary32 tensor or refuse any non-finite value."""

    if not bool(np.isfinite(tensor).all()):
        raise DataTypeError(f"{role} must contain only finite values")
