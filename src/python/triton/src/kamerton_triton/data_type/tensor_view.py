"""Backend-neutral nine-field TensorView descriptors and admitted bindings."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_python_shared.data_type.storage import TensorViewClass

from .element_data_type import ElementDataType
from .layout import (
    MAXIMUM_UNSIGNED_64,
    NormalizedLayoutTransform,
    TensorViewErrorCode,
    _checked_add,
    _checked_multiply,
    _classify_view,
    _refuse,
    _require_permutation,
    _require_rank,
    _slowest_to_fastest_axis_order,
)

_STORAGE_IDENTITY_TOKEN = object()
_TENSOR_VIEW_ADMISSION_TOKEN = object()
_BACKEND_ACCESS_TOKEN = object()


class StorageIdentity:
    """Opaque identity retaining one exact backend storage allocation."""

    __slots__ = ("__backend_identity",)

    def __init__(self, backend_identity: object, token: object) -> None:
        if token is not _STORAGE_IDENTITY_TOKEN:
            raise TypeError("storage identities are created only by TensorView admission")
        self.__backend_identity = backend_identity

    @classmethod
    def _capture(cls, backend_identity: object) -> StorageIdentity:
        """Capture one adapter-owned identity without interpreting the backend object."""

        return cls(backend_identity, _STORAGE_IDENTITY_TOKEN)

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, StorageIdentity)
            and self.__backend_identity is other.__backend_identity
        )

    def __hash__(self) -> int:
        return id(self.__backend_identity)

    def __repr__(self) -> str:
        return "StorageIdentity(..)"


@dataclass(frozen=True, slots=True)
class TensorViewDescriptor:
    """Detached immutable snapshot of the nine LAYOUT-001 TensorView fields."""

    rank: int
    shape_dimensions: tuple[int, ...]
    strides_elements: tuple[int, ...]
    storage_offset_elements: int
    storage_extent_elements: int
    storage_identity: StorageIdentity
    axis_order: tuple[int, ...]
    transform: NormalizedLayoutTransform
    element_dtype: ElementDataType

    def __post_init__(self) -> None:
        _require_rank(self.rank)
        if type(self.storage_identity) is not StorageIdentity:
            _refuse(
                TensorViewErrorCode.STORAGE_IDENTITY_MISMATCH,
                "storage identity must be captured by TensorView admission",
            )
        if type(self.transform) is not NormalizedLayoutTransform:
            _refuse(
                TensorViewErrorCode.INVALID_TRANSFORM,
                "transform must be a NormalizedLayoutTransform",
            )
        if type(self.element_dtype) is not ElementDataType:
            _refuse(
                TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
                "element dtype must be a closed ElementDataType value",
            )
        if (
            type(self.shape_dimensions) is not tuple
            or type(self.strides_elements) is not tuple
            or type(self.axis_order) is not tuple
            or self.rank != len(self.shape_dimensions)
            or self.rank != len(self.strides_elements)
            or self.rank != len(self.axis_order)
            or self.rank != len(self.transform.source_axis_for_logical_axis)
            or self.rank != len(self.transform.step_elements)
        ):
            _refuse(
                TensorViewErrorCode.DESCRIPTOR_RANK_MISMATCH,
                "all TensorView descriptor vectors must have exactly rank entries",
            )
        if any(
            type(dimension) is not int or not 1 <= dimension <= MAXIMUM_UNSIGNED_64
            for dimension in self.shape_dimensions
        ):
            _refuse(
                TensorViewErrorCode.DIMENSION_OUT_OF_RANGE,
                "tensor dimensions must be positive unsigned-64 integers",
            )
        if any(
            type(stride) is not int or not 1 <= stride <= MAXIMUM_UNSIGNED_64
            for stride in self.strides_elements
        ):
            _refuse(
                TensorViewErrorCode.STRIDE_OUT_OF_RANGE,
                "tensor strides must be positive unsigned-64 element counts",
            )
        _require_steps_divide_strides(self)
        if (
            type(self.storage_offset_elements) is not int
            or not 0 <= self.storage_offset_elements <= MAXIMUM_UNSIGNED_64
        ):
            _refuse(
                TensorViewErrorCode.STORAGE_OFFSET_OUT_OF_RANGE,
                "storage offset must be an unsigned-64 element count",
            )
        if (
            type(self.storage_extent_elements) is not int
            or not 1 <= self.storage_extent_elements <= MAXIMUM_UNSIGNED_64
        ):
            _refuse(
                TensorViewErrorCode.STORAGE_EXTENT_OUT_OF_RANGE,
                "storage extent must be a positive unsigned-64 element count",
            )
        _require_permutation(
            self.axis_order,
            TensorViewErrorCode.INVALID_AXIS_ORDER,
            "axis order",
        )
        if self.axis_order != _slowest_to_fastest_axis_order(self.strides_elements):
            _refuse(
                TensorViewErrorCode.AXIS_ORDER_MISMATCH,
                "axis order must match deterministic slowest-to-fastest strides",
            )
        _validate_bounds_and_nonoverlap(self)

    @property
    def view_class(self) -> TensorViewClass:
        return _classify_view(
            self.shape_dimensions,
            self.strides_elements,
            self.storage_offset_elements,
            self.axis_order,
            self.transform,
        )

    @property
    def element_count(self) -> int:
        count = 1
        for dimension in self.shape_dimensions:
            count = _checked_multiply(count, dimension)
        return count


def _require_steps_divide_strides(descriptor: TensorViewDescriptor) -> None:
    """Refuse a transform step that the captured strides contradict.

    LAYOUT-001 transform: a view stepped by step_elements[axis] over its source has stride
    source_stride * step, so each varying axis's stride is a whole multiple of its step. A
    descriptor claiming a step its strides contradict would misreport its view class (for example
    contiguous storage classed as positive-step slicing). Unit axes cannot vary and are exempt,
    as in the nonoverlap proof.
    """

    if any(
        dimension > 1 and stride % step != 0
        for dimension, stride, step in zip(
            descriptor.shape_dimensions,
            descriptor.strides_elements,
            descriptor.transform.step_elements,
            strict=True,
        )
    ):
        _refuse(
            TensorViewErrorCode.TRANSFORM_STRIDE_MISMATCH,
            "each layout transform step must divide the stride of its varying logical axis",
        )


class TensorView:
    """One admitted logical view with no public writable backend handle."""

    __slots__ = ("__backend_binding", "_descriptor")

    def __init__(
        self,
        backend_binding: object,
        descriptor: TensorViewDescriptor,
        admission_token: object,
    ) -> None:
        if admission_token is not _TENSOR_VIEW_ADMISSION_TOKEN:
            raise TypeError("TensorViews are created only by authenticated admission")
        if type(descriptor) is not TensorViewDescriptor:
            raise TypeError("descriptor must be an exact TensorViewDescriptor")
        self.__backend_binding = backend_binding
        self._descriptor = descriptor

    @property
    def descriptor(self) -> TensorViewDescriptor:
        return self._descriptor

    @property
    def view_class(self) -> TensorViewClass:
        return self._descriptor.view_class

    def _borrow_backend_binding(self, access_token: object) -> object:
        if access_token is not _BACKEND_ACCESS_TOKEN:
            raise TypeError("TensorView backend bindings are adapter-internal")
        return self.__backend_binding


def _admit_backend_binding(
    backend_binding: object,
    descriptor: TensorViewDescriptor,
) -> TensorView:
    """Seal an adapter-authenticated binding behind the semantic TensorView surface."""

    return TensorView(backend_binding, descriptor, _TENSOR_VIEW_ADMISSION_TOKEN)


def _borrow_backend_binding(view: TensorView) -> object:
    """Return an opaque binding only to an internal backend adapter."""

    if type(view) is not TensorView:
        raise TypeError("backend binding access requires an exact admitted TensorView")
    return view._borrow_backend_binding(_BACKEND_ACCESS_TOKEN)


def _validate_bounds_and_nonoverlap(descriptor: TensorViewDescriptor) -> None:
    maximum_address = descriptor.storage_offset_elements
    varying_axes: list[int] = []
    for axis, (dimension, stride) in enumerate(
        zip(descriptor.shape_dimensions, descriptor.strides_elements, strict=True)
    ):
        maximum_address = _checked_add(
            maximum_address,
            _checked_multiply(dimension - 1, stride),
        )
        if dimension > 1:
            varying_axes.append(axis)
    if maximum_address >= descriptor.storage_extent_elements:
        _refuse(
            TensorViewErrorCode.OUT_OF_BOUNDS,
            "maximum addressed tensor element exceeds the storage extent",
        )

    varying_axes.sort(key=lambda axis: (descriptor.strides_elements[axis], axis))
    covered_span_elements = 1
    for axis in varying_axes:
        stride = descriptor.strides_elements[axis]
        if stride < covered_span_elements:
            _refuse(
                TensorViewErrorCode.OVERLAPPING_ELEMENTS,
                "tensor view fails the conservative nonoverlap proof",
            )
        covered_span_elements = _checked_add(
            covered_span_elements,
            _checked_multiply(descriptor.shape_dimensions[axis] - 1, stride),
        )
    if (
        _checked_add(descriptor.storage_offset_elements, covered_span_elements)
        > descriptor.storage_extent_elements
    ):
        _refuse(
            TensorViewErrorCode.OUT_OF_BOUNDS,
            "tensor covered span exceeds the storage extent",
        )
