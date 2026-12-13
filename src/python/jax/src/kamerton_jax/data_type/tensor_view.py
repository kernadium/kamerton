"""Opaque authenticated JAX bindings with complete TensorView descriptors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from kamerton_python_shared.data_type.storage import TensorViewClass, tensor_view_class_value

from .element_data_type import ElementDataType
from .layout import (
    NormalizedLayoutTransform,
    canonical_row_major_strides,
)

_STORAGE_IDENTITY_TOKEN = object()
_TENSOR_VIEW_ADMISSION_TOKEN = object()
_BACKEND_ACCESS_TOKEN = object()
_DATA_TYPE_OPERATION_ACCESS_TOKEN = object()


class _DataTypeOperationPort(Protocol):
    """Vendor adapter operations retained by one authenticated TensorView."""

    def convert_tensor(
        self,
        source: TensorView,
        destination_dtype: ElementDataType,
    ) -> TensorView: ...

    def validate_finite(self, source: TensorView) -> None: ...


class StorageIdentity:
    """Opaque identity for one exact device allocation."""

    __slots__ = ("__device_allocation_key",)

    def __init__(self, device_allocation_key: tuple[str, int, int], token: object) -> None:
        if token is not _STORAGE_IDENTITY_TOKEN:
            raise TypeError("storage identities are adapter-owned")
        self.__device_allocation_key = device_allocation_key

    @classmethod
    def _capture(cls, device_allocation_key: tuple[str, int, int]) -> StorageIdentity:
        return cls(device_allocation_key, _STORAGE_IDENTITY_TOKEN)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, StorageIdentity) and (
            self.__device_allocation_key == other.__device_allocation_key
        )

    def __hash__(self) -> int:
        return hash(self.__device_allocation_key)

    def __repr__(self) -> str:
        return "StorageIdentity(..)"


@dataclass(frozen=True, slots=True)
class TensorViewDescriptor:
    """Immutable snapshot of all nine LAYOUT-001 TensorView fields."""

    rank: int
    shape_dimensions: tuple[int, ...]
    strides_elements: tuple[int, ...]
    storage_offset_elements: int
    storage_extent_elements: int
    storage_identity: StorageIdentity
    axis_order: tuple[int, ...]
    transform: NormalizedLayoutTransform
    element_dtype: ElementDataType

    @property
    def view_class(self) -> TensorViewClass:
        canonical = self.strides_elements == canonical_row_major_strides(self.shape_dimensions)
        return TensorViewClass(
            tensor_view_class_value(
                self.rank, canonical, self.storage_offset_elements, self.axis_order, self.transform
            )
        )


class TensorView:
    """One admitted view that never exposes its JAX allocation publicly."""

    __slots__ = ("__backend_binding", "__data_type_operation_port", "__descriptor")

    def __init__(
        self,
        backend_binding: object,
        data_type_operation_port: _DataTypeOperationPort,
        descriptor: TensorViewDescriptor,
        admission_token: object,
    ) -> None:
        if admission_token is not _TENSOR_VIEW_ADMISSION_TOKEN:
            raise TypeError("TensorViews are created only by authenticated admission")
        self.__backend_binding = backend_binding
        self.__data_type_operation_port = data_type_operation_port
        self.__descriptor = descriptor

    @property
    def descriptor(self) -> TensorViewDescriptor:
        return self.__descriptor

    @property
    def view_class(self) -> TensorViewClass:
        return self.__descriptor.view_class

    def _borrow_backend_binding(self, access_token: object) -> object:
        if access_token is not _BACKEND_ACCESS_TOKEN:
            raise TypeError("TensorView backend bindings are adapter-internal")
        return self.__backend_binding

    def _borrow_data_type_operation_port(
        self,
        access_token: object,
    ) -> _DataTypeOperationPort:
        if access_token is not _DATA_TYPE_OPERATION_ACCESS_TOKEN:
            raise TypeError("TensorView dtype operations are facade-internal")
        return self.__data_type_operation_port


def _admit_backend_binding(
    binding: object,
    data_type_operation_port: _DataTypeOperationPort,
    descriptor: TensorViewDescriptor,
) -> TensorView:
    return TensorView(
        binding,
        data_type_operation_port,
        descriptor,
        _TENSOR_VIEW_ADMISSION_TOKEN,
    )


def _borrow_backend_binding(view: TensorView) -> object:
    if type(view) is not TensorView:
        raise TypeError("backend access requires an exact admitted TensorView")
    return view._borrow_backend_binding(_BACKEND_ACCESS_TOKEN)


def _borrow_data_type_operation_port(view: TensorView) -> _DataTypeOperationPort:
    if type(view) is not TensorView:
        raise TypeError("dtype operation access requires an exact admitted TensorView")
    return view._borrow_data_type_operation_port(_DATA_TYPE_OPERATION_ACCESS_TOKEN)
