"""Bounded TensorPack sources and staged destinations for optimizer state."""

from types import MappingProxyType
from typing import BinaryIO, Final, cast

import numpy as np

from ...configuration import OptimizerVariant
from ...errors import CanonicalReferenceError
from ...tensorpack import TensorDType, TensorRecordSource
from ..ports import OptimizerParameterPlan
from ..update.core import OptimizerState
from .state_records import (
    _optimizer_state_tensor_mapping,
    _validate_tensors,
    _variant,
    optimizer_state_from_tensors,
    optimizer_state_layout,
)

_CHUNK_BYTE_COUNT: Final = 1 << 16


def _numpy_dtype(dtype: TensorDType) -> np.dtype[np.generic]:
    if dtype is TensorDType.FP32:
        return np.dtype(np.float32)
    if dtype is TensorDType.UINT8:
        return np.dtype(np.uint8)
    if dtype is TensorDType.UINT64:
        return np.dtype(np.uint64)
    raise CanonicalReferenceError("unsupported optimizer-state TensorPack dtype")


def _wire_dtype(dtype: TensorDType) -> np.dtype[np.generic]:
    if dtype is TensorDType.FP32:
        return np.dtype("<f4")
    if dtype is TensorDType.UINT8:
        return np.dtype(np.uint8)
    if dtype is TensorDType.UINT64:
        return np.dtype("<u8")
    raise CanonicalReferenceError("unsupported optimizer-state TensorPack dtype")


class _ArraySource:
    def __init__(self, value: np.ndarray, dtype: TensorDType) -> None:
        if value.dtype != _numpy_dtype(dtype) or not value.flags.c_contiguous:
            raise CanonicalReferenceError(
                "optimizer-state source must be contiguous canonical data"
            )
        self._flat = value.reshape(-1)
        self._wire_dtype = _wire_dtype(dtype)
        self._item_size = dtype.byte_count
        self._byte_count = value.size * self._item_size
        self._offset = 0
        self._closed = False

    def read(self, size: int = -1) -> bytes:
        if self._closed:
            raise ValueError("I/O operation on closed optimizer-state source")
        if type(size) is not int:
            raise TypeError("optimizer-state source read size must be an integer")
        remaining = self._byte_count - self._offset
        if remaining == 0 or size == 0:
            return b""
        requested = min(remaining, _CHUNK_BYTE_COUNT if size < 0 else size, _CHUNK_BYTE_COUNT)
        if requested < 0:
            raise ValueError("optimizer-state source read size must be nonnegative or -1")
        start_element = self._offset // self._item_size
        end_offset = self._offset + requested
        end_element = (end_offset + self._item_size - 1) // self._item_size
        segment_start = self._offset - start_element * self._item_size
        encoded = (
            self._flat[start_element:end_element]
            .astype(self._wire_dtype, copy=False)
            .tobytes(order="C")
        )
        payload = encoded[segment_start : segment_start + requested]
        self._offset = end_offset
        return payload

    def close(self) -> None:
        self._closed = True


def optimizer_state_record_sources(
    parameter_plan: OptimizerParameterPlan,
    state: OptimizerState,
) -> tuple[TensorRecordSource, ...]:
    """Map authenticated semantic arrays to reopenable bounded record sources."""

    _variant_value, layout, tensors = _optimizer_state_tensor_mapping(parameter_plan, state)
    sources: list[TensorRecordSource] = []
    for name, (dtype, shape) in layout.items():
        value = tensors[name]

        def open_payload(
            captured: np.ndarray = value,
            captured_dtype: TensorDType = dtype,
        ) -> BinaryIO:
            return cast(BinaryIO, _ArraySource(captured, captured_dtype))

        sources.append(
            TensorRecordSource(
                name=name,
                dtype=dtype,
                shape=shape,
                payload_byte_count=value.size * dtype.byte_count,
                open_payload=open_payload,
            )
        )
    return tuple(sources)


class _ArrayDestination:
    def __init__(self, value: np.ndarray, dtype: TensorDType) -> None:
        self.value = value
        self._flat = value.reshape(-1)
        self._wire_dtype = _wire_dtype(dtype)
        self._item_size = dtype.byte_count
        self._expected = value.size * self._item_size
        self._written = 0
        self._element_offset = 0
        self._carry = bytearray()
        self.closed = False

    def write(self, payload: bytes | bytearray | memoryview) -> int:
        if self.closed:
            raise ValueError("I/O operation on closed optimizer-state destination")
        view = memoryview(payload)
        if len(view) > _CHUNK_BYTE_COUNT:
            raise CanonicalReferenceError("optimizer-state destination chunk exceeds its bound")
        if self._written + len(view) > self._expected:
            raise CanonicalReferenceError("optimizer-state payload exceeds its declared extent")
        combined = bytes(self._carry) + bytes(view)
        complete_byte_count = len(combined) - len(combined) % self._item_size
        if complete_byte_count:
            decoded = np.frombuffer(combined[:complete_byte_count], dtype=self._wire_dtype)
            end = self._element_offset + decoded.size
            self._flat[self._element_offset : end] = decoded
            self._element_offset = end
        self._carry = bytearray(combined[complete_byte_count:])
        self._written += len(view)
        return len(view)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._written != self._expected or self._carry:
            self._carry.clear()
            raise CanonicalReferenceError("optimizer-state payload ended before its exact extent")

    def clear(self) -> None:
        self._carry.clear()
        self.value.fill(0)


class OptimizerStateStagedRecordSink:
    """Build no visible state until every TensorPack byte and record authenticates."""

    def __init__(
        self,
        parameter_plan: OptimizerParameterPlan,
        optimizer_variant: OptimizerVariant,
    ) -> None:
        self._parameter_plan = parameter_plan
        self._variant = _variant(optimizer_variant)
        self._layout = optimizer_state_layout(parameter_plan, self._variant)
        self._expected_names = tuple(sorted(self._layout, key=lambda name: name.encode("utf-8")))
        self._arrays: dict[str, np.ndarray] = {}
        self._destinations: list[_ArrayDestination] = []
        self._committed = False
        self._aborted = False

    def open_record(
        self,
        *,
        name: str,
        dtype: TensorDType,
        shape: tuple[int, ...],
        payload_byte_count: int,
    ) -> BinaryIO:
        if self._committed or self._aborted or len(self._arrays) >= len(self._expected_names):
            raise CanonicalReferenceError("optimizer-state staged sink is no longer writable")
        expected_name = self._expected_names[len(self._arrays)]
        expected_dtype, expected_shape = self._layout.get(name, (None, ()))
        if (
            name != expected_name
            or dtype is not expected_dtype
            or shape != expected_shape
            or payload_byte_count != int(np.prod(shape, dtype=object)) * dtype.byte_count
        ):
            raise CanonicalReferenceError(
                "optimizer state TensorPack inventory is incomplete or unexpected"
            )
        value = np.empty(shape, dtype=_numpy_dtype(dtype), order="C")
        destination = _ArrayDestination(value, dtype)
        self._arrays[name] = value
        self._destinations.append(destination)
        return cast(BinaryIO, destination)

    def commit(self) -> None:
        if self._committed or self._aborted:
            raise CanonicalReferenceError("optimizer-state staged sink cannot commit twice")
        if tuple(self._arrays) != self._expected_names or any(
            not destination.closed for destination in self._destinations
        ):
            raise CanonicalReferenceError(
                "optimizer state TensorPack inventory is incomplete or unexpected"
            )
        tensors = MappingProxyType({name: self._arrays[name] for name in self._layout})
        _validate_tensors(self._parameter_plan, self._variant, tensors)
        self._committed = True

    def abort(self) -> None:
        if self._aborted:
            return
        for destination in self._destinations:
            destination.clear()
        self._arrays.clear()
        self._aborted = True
        self._committed = False

    def optimizer_state(self, parameter_generation_id: str) -> OptimizerState:
        """Return the private semantic state only after complete stream authentication."""

        if not self._committed or self._aborted:
            raise CanonicalReferenceError("optimizer-state staged sink is not committed")
        tensors = MappingProxyType({name: self._arrays[name] for name in self._layout})
        return optimizer_state_from_tensors(
            self._parameter_plan,
            tensors,
            optimizer_variant=self._variant,
            parameter_generation_id=parameter_generation_id,
        )


__all__ = ["OptimizerStateStagedRecordSink", "optimizer_state_record_sources"]
