"""Immutable witness-owned payloads and complete lifecycle input/state identities."""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
import torch
from numpy.typing import NDArray

from witnesses.pytorch_lifecycle.pytorch_lifecycle_identity import (
    framed_digest,
    stored_array_identity,
)

type RecordDtype = Literal["fp32", "uint8", "uint32", "uint64"]
type FloatArray = NDArray[np.float32]
type _Scalar = np.float32 | np.uint8 | np.uint32 | np.uint64
_DTYPES: dict[RecordDtype, np.dtype[_Scalar]] = {
    "fp32": np.dtype("<f4"),
    "uint8": np.dtype("u1"),
    "uint32": np.dtype("<u4"),
    "uint64": np.dtype("<u8"),
}


@dataclass(frozen=True, slots=True)
class StoredArray:
    """Exact little-endian immutable bytes; shape and dtype participate in identity."""

    name: str
    dtype: RecordDtype
    shape: tuple[int, ...]
    payload: bytes

    def __post_init__(self) -> None:
        if (
            type(self.name) is not str
            or not self.name
            or self.dtype not in _DTYPES
            or type(self.payload) is not bytes
            or type(self.shape) is not tuple
            or any(type(value) is not int or value <= 0 for value in self.shape)
            or len(self.payload) != math.prod(self.shape) * _DTYPES[self.dtype].itemsize
        ):
            raise ValueError("witness array name, dtype, shape or payload is malformed")
        if self.dtype == "fp32" and not bool(np.isfinite(self.array()).all()):
            raise ValueError("witness fp32 array must be finite")

    def array(self) -> NDArray[_Scalar]:
        return np.frombuffer(self.payload, dtype=_DTYPES[self.dtype]).reshape(self.shape)

    def tensor(self) -> torch.Tensor:
        return torch.from_numpy(self.array().copy()).to(device="cpu", dtype=torch.float64)

    def float32(self) -> FloatArray:
        if self.dtype != "fp32":
            raise ValueError("witness graph input requires fp32 storage")
        return cast(FloatArray, self.array())

    @property
    def sha256(self) -> str:
        return stored_array_identity(self.name, self.dtype, self.shape, self.payload)


def stored_array(name: str, value: torch.Tensor, dtype: RecordDtype = "fp32") -> StoredArray:
    """Materialize a private CPU tensor exactly once into its declared persisted dtype."""
    if value.device.type != "cpu":
        raise ValueError("first lifecycle witness is CPU-only")
    np_value = value.detach().numpy().astype(_DTYPES[dtype], copy=True)
    return StoredArray(name, dtype, tuple(value.shape), np_value.tobytes(order="C"))


def input_array(name: str, value: FloatArray) -> StoredArray:
    if not isinstance(value, np.ndarray) or value.dtype != np.dtype(np.float32):
        raise ValueError("first witness input requires an actual fp32 ndarray")
    return StoredArray(name, "fp32", value.shape, value.astype("<f4").tobytes(order="C"))


def records_digest(records: Iterable[StoredArray]) -> str:
    values = tuple(records)
    names = tuple(value.name for value in values)
    if len(names) != len(set(names)):
        raise ValueError("first witness records have duplicate names")
    return framed_digest("kamerton-first-witness-records-v1", (value.sha256 for value in values))
