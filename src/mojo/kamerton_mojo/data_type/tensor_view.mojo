"""Stdlib-only rank-generic LAYOUT-001 tensor views."""

from std.memory import ArcPointer

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.data_type.errors import DataTypeError
from kamerton_mojo.data_type.storage_identity import RetainedStorageIdentity
from kamerton_mojo.data_type.tensor_extent import (
    TensorExtent,
    checked_add_u64,
    checked_multiply_u64,
)


@fieldwise_init
struct TensorViewClass(Equatable, ImplicitlyCopyable):
    """One of the four ordered public LAYOUT-001 view classes."""

    var _code: UInt8

    comptime contiguous_zero_offset_row_major = TensorViewClass(_code=0)
    comptime transposed_or_permuted_zero_offset = TensorViewClass(_code=1)
    comptime offset_contiguous = TensorViewClass(_code=2)
    comptime strided_noncontiguous = TensorViewClass(_code=3)

    def identifier(self) -> String:
        if self == Self.contiguous_zero_offset_row_major:
            return "contiguous_zero_offset_row_major"
        if self == Self.transposed_or_permuted_zero_offset:
            return "transposed_or_permuted_zero_offset"
        if self == Self.offset_contiguous:
            return "offset_contiguous"
        if self == Self.strided_noncontiguous:
            return "strided_noncontiguous"
        return "unknown_tensor_view_class"


def _is_axis_permutation(axes: List[UInt8], rank: Int) -> Bool:
    if len(axes) != rank:
        return False
    var seen = List[Bool](length=rank, fill=False)
    for axis in axes:
        if Int(axis) >= rank or seen[Int(axis)]:
            return False
        seen[Int(axis)] = True
    return True


struct NormalizedLayoutTransform(Movable):
    """Exact source-axis permutation and positive logical-axis steps."""

    var _source_axis_for_logical_axis: List[UInt8]
    var _step_elements: List[UInt64]

    def __init__(
        out self,
        source_axis_for_logical_axis: List[UInt8],
        step_elements: List[UInt64],
    ) raises DataTypeError:
        if not _is_axis_permutation(
            source_axis_for_logical_axis,
            len(source_axis_for_logical_axis),
        ) or len(source_axis_for_logical_axis) != len(step_elements):
            raise DataTypeError.unsupported_view
        for step in step_elements:
            if step == 0:
                raise DataTypeError.unsupported_view
        self._source_axis_for_logical_axis = source_axis_for_logical_axis.copy()
        self._step_elements = step_elements.copy()

    def copy(self) raises DataTypeError -> Self:
        return Self(self._source_axis_for_logical_axis, self._step_elements)

    def source_axes(self) -> List[UInt8]:
        return self._source_axis_for_logical_axis.copy()

    def steps(self) -> List[UInt64]:
        return self._step_elements.copy()

    def is_identity(self) -> Bool:
        for logical_axis in range(len(self._step_elements)):
            if (
                self._source_axis_for_logical_axis[logical_axis]
                != UInt8(logical_axis)
                or self._step_elements[logical_axis] != 1
            ):
                return False
        return True

    def has_nonidentity_permutation(self) -> Bool:
        for logical_axis in range(len(self._source_axis_for_logical_axis)):
            if self._source_axis_for_logical_axis[logical_axis] != UInt8(
                logical_axis
            ):
                return True
        return False


def identity_layout_transform(
    rank: Int,
) raises DataTypeError -> NormalizedLayoutTransform:
    if rank < 0 or rank > 8:
        raise DataTypeError.unsupported_view
    var axes = List[UInt8](capacity=rank)
    var steps = List[UInt64](capacity=rank)
    for axis in range(rank):
        axes.append(UInt8(axis))
        steps.append(1)
    return NormalizedLayoutTransform(axes, steps)


def _copy_shape(value: TensorExtent) raises DataTypeError -> TensorExtent:
    try:
        return value.copy()
    except _:
        raise DataTypeError.unsupported_view


def canonical_row_major_strides(
    dimensions: List[UInt64],
) raises DataTypeError -> List[UInt64]:
    _ = TensorExtent(dimensions)
    var strides = List[UInt64](length=len(dimensions), fill=0)
    var next_stride = UInt64(1)
    for axis in range(len(dimensions) - 1, -1, -1):
        strides[axis] = next_stride
        if next_stride > UInt64.MAX // dimensions[axis]:
            raise DataTypeError.extent_overflow
        next_stride *= dimensions[axis]
    return strides^


def _checked_add(left: UInt64, right: UInt64) raises DataTypeError -> UInt64:
    return checked_add_u64(left, right, DataTypeError.extent_overflow)


def _checked_multiply(
    left: UInt64, right: UInt64
) raises DataTypeError -> UInt64:
    return checked_multiply_u64(left, right, DataTypeError.extent_overflow)


def _require_axis_order(
    axis_order: List[UInt8], strides: List[UInt64]
) raises DataTypeError:
    if not _is_axis_permutation(axis_order, len(strides)):
        raise DataTypeError.unsupported_view
    for order_index in range(1, len(axis_order)):
        var previous_axis = Int(axis_order[order_index - 1])
        var current_axis = Int(axis_order[order_index])
        if strides[previous_axis] < strides[current_axis] or (
            strides[previous_axis] == strides[current_axis]
            and previous_axis > current_axis
        ):
            raise DataTypeError.unsupported_view


def _require_storage_payload(
    storage_bits: List[UInt64], element_data_type: ElementDataType
) raises DataTypeError:
    var identifier = element_data_type.identifier()
    var maximum = UInt64.MAX
    if identifier == "fp32" or identifier == "uint32":
        maximum = UInt64(UInt32.MAX)
    elif identifier == "fp16" or identifier == "bf16":
        maximum = UInt64(UInt16.MAX)
    elif identifier == "uint8" or identifier == "int8":
        maximum = UInt64(UInt8.MAX)
    for bits in storage_bits:
        if bits > maximum:
            raise DataTypeError.unsupported_view


def _identity_axes(axes: List[UInt8]) -> Bool:
    for axis in range(len(axes)):
        if axes[axis] != UInt8(axis):
            return False
    return True


def _classify(
    shape: TensorExtent,
    strides: List[UInt64],
    storage_offset: UInt64,
    axis_order: List[UInt8],
    transform: NormalizedLayoutTransform,
) raises DataTypeError -> TensorViewClass:
    var canonical = canonical_row_major_strides(shape.dimensions())
    if (
        storage_offset == 0
        and _identity_axes(axis_order)
        and transform.is_identity()
        and strides == canonical
    ):
        return TensorViewClass.contiguous_zero_offset_row_major
    if storage_offset == 0 and (
        not _identity_axes(axis_order)
        or transform.has_nonidentity_permutation()
    ):
        return TensorViewClass.transposed_or_permuted_zero_offset
    if storage_offset != 0 and transform.is_identity() and strides == canonical:
        return TensorViewClass.offset_contiguous
    return TensorViewClass.strided_noncontiguous


def _require_nonoverlapping_extent(
    dimensions: List[UInt64],
    strides_elements: List[UInt64],
    storage_offset_elements: UInt64,
    storage_extent_elements: UInt64,
) raises DataTypeError:
    var ordered_axes = List[Int](capacity=len(dimensions))
    for axis in range(len(dimensions)):
        if dimensions[axis] > 1:
            var insertion = len(ordered_axes)
            while (
                insertion > 0
                and strides_elements[ordered_axes[insertion - 1]]
                > strides_elements[axis]
            ):
                insertion -= 1
            ordered_axes.insert(insertion, axis)
    var covered_span = UInt64(1)
    for axis in ordered_axes:
        if strides_elements[axis] < covered_span:
            raise DataTypeError.unsupported_view
        covered_span = _checked_add(
            covered_span,
            _checked_multiply(dimensions[axis] - 1, strides_elements[axis]),
        )
    if (
        _checked_add(storage_offset_elements, covered_span)
        > storage_extent_elements
    ):
        raise DataTypeError.unsupported_view


struct TensorView(Movable):
    """Validated read-only owner-bound LAYOUT-001 tensor view."""

    var _storage_owner: ArcPointer[List[UInt64]]
    var _shape: TensorExtent
    var _strides_elements: List[UInt64]
    var _storage_offset_elements: UInt64
    var _storage_extent_elements: UInt64
    var _storage_identity: RetainedStorageIdentity
    var _axis_order: List[UInt8]
    var _transform: NormalizedLayoutTransform
    var _element_data_type: ElementDataType
    var _view_class: TensorViewClass

    def __init__(
        out self,
        var storage_bits: List[UInt64],
        dimensions: List[UInt64],
        strides_elements: List[UInt64],
        storage_offset_elements: UInt64,
        storage_extent_elements: UInt64,
        axis_order: List[UInt8],
        transform: NormalizedLayoutTransform,
        element_data_type: ElementDataType,
    ) raises DataTypeError:
        var shape = TensorExtent(dimensions)
        var rank = Int(shape.rank())
        if (
            len(strides_elements) != rank
            or storage_extent_elements == 0
            or storage_extent_elements != UInt64(len(storage_bits))
        ):
            raise DataTypeError.unsupported_view
        for stride in strides_elements:
            if stride == 0:
                raise DataTypeError.unsupported_view
        _require_axis_order(axis_order, strides_elements)
        if len(transform.steps()) != rank:
            raise DataTypeError.unsupported_view
        _require_storage_payload(storage_bits, element_data_type)
        var maximum_address = storage_offset_elements
        for axis in range(rank):
            maximum_address = _checked_add(
                maximum_address,
                _checked_multiply(dimensions[axis] - 1, strides_elements[axis]),
            )
        if maximum_address >= storage_extent_elements:
            raise DataTypeError.unsupported_view
        _require_nonoverlapping_extent(
            dimensions,
            strides_elements,
            storage_offset_elements,
            storage_extent_elements,
        )
        var storage_owner = ArcPointer(storage_bits^)
        self._storage_owner = storage_owner.copy()
        self._shape = _copy_shape(shape)
        self._strides_elements = strides_elements.copy()
        self._storage_offset_elements = storage_offset_elements
        self._storage_extent_elements = storage_extent_elements
        self._storage_identity = RetainedStorageIdentity(storage_owner.copy())
        self._axis_order = axis_order.copy()
        self._transform = transform.copy()
        self._element_data_type = element_data_type
        self._view_class = _classify(
            shape,
            strides_elements,
            storage_offset_elements,
            axis_order,
            transform,
        )

    def __init__(out self, source: Self) raises DataTypeError:
        """Retain one descriptor over the same immutable storage allocation."""

        self._storage_owner = source._storage_owner.copy()
        self._shape = _copy_shape(source._shape)
        self._strides_elements = source._strides_elements.copy()
        self._storage_offset_elements = source._storage_offset_elements
        self._storage_extent_elements = source._storage_extent_elements
        self._storage_identity = source._storage_identity.copy()
        self._axis_order = source._axis_order.copy()
        self._transform = source._transform.copy()
        self._element_data_type = source._element_data_type
        self._view_class = source._view_class

    @staticmethod
    def contiguous(
        var storage_bits: List[UInt64],
        dimensions: List[UInt64],
        element_data_type: ElementDataType,
    ) raises DataTypeError -> Self:
        """Admit one freshly owned canonical row-major allocation."""
        var strides = canonical_row_major_strides(dimensions)
        var axis_order = List[UInt8](capacity=len(dimensions))
        for axis in range(len(dimensions)):
            axis_order.append(UInt8(axis))
        var transform = identity_layout_transform(len(dimensions))
        var storage_extent = UInt64(len(storage_bits))
        return Self(
            storage_bits^,
            dimensions,
            strides,
            0,
            storage_extent,
            axis_order,
            transform,
            element_data_type,
        )

    def storage_bits(self) -> List[UInt64]:
        return self._storage_owner[].copy()

    def retained_copy(self) raises DataTypeError -> Self:
        return Self(self)

    def shape_dimensions(self) -> List[UInt64]:
        return self._shape.dimensions()

    def element_count(self) -> UInt64:
        return self._shape.checked_element_count()

    def strides_elements(self) -> List[UInt64]:
        return self._strides_elements.copy()

    def storage_offset_elements(self) -> UInt64:
        return self._storage_offset_elements

    def storage_extent_elements(self) -> UInt64:
        return self._storage_extent_elements

    def axis_order(self) -> List[UInt8]:
        return self._axis_order.copy()

    def transform_source_axes(self) -> List[UInt8]:
        return self._transform.source_axes()

    def transform_steps(self) -> List[UInt64]:
        return self._transform.steps()

    def rank(self) -> UInt8:
        return self._shape.rank()

    def element_data_type(self) -> ElementDataType:
        return self._element_data_type

    def storage_identity(self) -> String:
        return self._storage_identity.value()

    def retained_storage_identity(
        self,
    ) raises DataTypeError -> RetainedStorageIdentity:
        return self._storage_identity.copy()

    def view_class(self) -> TensorViewClass:
        return self._view_class

    def _has_intact_contiguous_storage(self) -> Bool:
        return (
            self._view_class == TensorViewClass.contiguous_zero_offset_row_major
            and self._storage_offset_elements == 0
            and self.element_count() <= self._storage_extent_elements
            and self.element_count() <= UInt64(len(self._storage_owner[]))
        )

    def logical_bits(
        self, logical_index: UInt64
    ) raises DataTypeError -> UInt64:
        if logical_index >= self.element_count():
            raise DataTypeError.unsupported_view
        if (
            self._view_class == TensorViewClass.contiguous_zero_offset_row_major
            and self._storage_offset_elements == 0
        ):
            if logical_index >= self._storage_extent_elements:
                raise DataTypeError.unsupported_view
            return self._storage_owner[][Int(logical_index)]
        ref dimensions = self._shape._dimensions
        var remainder = logical_index
        var address = self._storage_offset_elements
        for axis in range(len(dimensions) - 1, -1, -1):
            var coordinate = remainder % dimensions[axis]
            remainder //= dimensions[axis]
            address = _checked_add(
                address,
                _checked_multiply(coordinate, self._strides_elements[axis]),
            )
        if address >= self._storage_extent_elements:
            raise DataTypeError.unsupported_view
        return self._storage_owner[][Int(address)]

    def contiguous_logical_bits(
        self, logical_index: UInt64
    ) raises DataTypeError -> UInt64:
        """Read one canonical contiguous element without descriptor materialization."""

        if (
            self._view_class != TensorViewClass.contiguous_zero_offset_row_major
            or logical_index >= self.element_count()
        ):
            raise DataTypeError.unsupported_view
        return self._storage_owner[][Int(logical_index)]
