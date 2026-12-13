"""Independent NumPy materialization of TensorPack records consumed by the witness."""

from collections.abc import Iterable, Mapping
from types import MappingProxyType
from typing import cast

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.tensorpack import TensorDType, TensorRecord

type WitnessArray = NDArray[np.float32] | NDArray[np.float64] | NDArray[np.uint32]


class WitnessRecordError(RuntimeError):
    """A valid TensorPack record uses a dtype outside the graph witness input surface."""


def _immutable(value: WitnessArray) -> WitnessArray:
    owned = value.copy(order="C")
    owned.flags.writeable = False
    return owned


def record_array(record: TensorRecord) -> WitnessArray:
    """Decode one graph-witness record without canonical numerical conversion code."""

    match record.dtype:
        case TensorDType.FP32:
            values = np.frombuffer(record.payload, dtype="<f4").reshape(record.shape)
            return _immutable(cast(NDArray[np.float32], values))
        case TensorDType.FP64:
            values = np.frombuffer(record.payload, dtype="<f8").reshape(record.shape)
            return _immutable(cast(NDArray[np.float64], values))
        case TensorDType.UINT32:
            values = np.frombuffer(record.payload, dtype="<u4").reshape(record.shape)
            return _immutable(cast(NDArray[np.uint32], values))
        case TensorDType.BF16:
            codes = np.frombuffer(record.payload, dtype="<u2").astype(np.uint32)
            binary32_bits = np.left_shift(codes, np.uint32(16))
            values = binary32_bits.view(np.float32).reshape(record.shape)
            return _immutable(values)
        case _:
            raise WitnessRecordError(f"the graph witness does not consume {record.dtype.name}")


def record_mapping(records: Iterable[TensorRecord]) -> Mapping[str, WitnessArray]:
    """Decode one unique-name record collection into immutable witness-owned arrays."""

    captured = tuple(records)
    mapped = {record.name: record_array(record) for record in captured}
    if len(mapped) != len(captured):
        raise WitnessRecordError("witness record collection contains duplicate names")
    return MappingProxyType(mapped)


__all__ = [
    "WitnessArray",
    "WitnessRecordError",
    "record_array",
    "record_mapping",
]
