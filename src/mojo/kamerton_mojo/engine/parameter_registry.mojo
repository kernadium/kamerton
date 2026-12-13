"""Immutable engine-owned parameter entries and canonical byte identity."""

from std.collections import List
from std.atomic import Atomic, Ordering
from std.memory import ArcPointer

from kamerton_mojo.configuration import ParameterShapeDescriptor
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.cryptography.sha256 import _Sha256Stream
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine.errors import ParameterInitializationError


def _append_bytes(mut destination: List[UInt8], source: String):
    destination.extend(source.as_bytes())


def _append_dimensions(mut destination: List[UInt8], dimensions: List[UInt64]):
    for axis in range(len(dimensions)):
        if axis != 0:
            destination.append(UInt8(ord(",")))
        _append_bytes(destination, String(dimensions[axis]))


def _finite_fp32_storage(storage_bits: List[UInt64]) -> Bool:
    for wide_bits in storage_bits:
        if wide_bits > UInt64(UInt32.MAX):
            return False
        var bits = UInt32(wide_bits)
        if (bits & UInt32(0x7F800000)) == UInt32(0x7F800000):
            return False
    return True


struct ParameterRegistryEntry(Movable):
    """One canonical descriptor and privately owned row-major fp32 view."""

    var _descriptor: ParameterShapeDescriptor
    var _values: TensorView

    def __init__(
        out self,
        var descriptor: ParameterShapeDescriptor,
        var values: TensorView,
    ) raises ParameterInitializationError:
        var descriptor_dimensions: List[UInt64]
        try:
            descriptor_dimensions = descriptor.shape().dimensions()
        except _:
            raise ParameterInitializationError.plan_mismatch
        if not _finite_fp32_storage(values._storage_owner[]):
            raise ParameterInitializationError.non_finite_value
        if (
            values.element_data_type().identifier() != "fp32"
            or values.view_class().identifier()
            != "contiguous_zero_offset_row_major"
            or values.storage_extent_elements() != values.element_count()
            or values.shape_dimensions() != descriptor_dimensions
        ):
            raise ParameterInitializationError.plan_mismatch
        self._descriptor = descriptor^
        self._values = values^

    def canonical_name(self) -> String:
        return self._descriptor.canonical_name()

    def shape_dimensions(self) -> List[UInt64]:
        return self._values.shape_dimensions()

    def storage_bits(self) -> List[UInt64]:
        return self._values.storage_bits()

    def logical_bits_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> UInt64:
        try:
            return self._values.contiguous_logical_bits(logical_index)
        except _:
            raise ParameterInitializationError.index_out_of_range

    def retained_view(
        self,
    ) raises ParameterInitializationError -> TensorView:
        try:
            return self._values.retained_copy()
        except _:
            raise ParameterInitializationError.plan_mismatch


struct _ParameterGenerationValidity(ImplicitlyCopyable):
    """Retained invalidation for immutable registry bytes, not borrowed storage."""

    var _current: ArcPointer[Atomic[UInt64]]

    def __init__(out self):
        var current = Atomic[UInt64](1)
        self._current = ArcPointer(current^)

    def is_current(ref self) -> Bool:
        return self._current[].load[ordering=Ordering.ACQUIRE]() == UInt64(1)

    def invalidate(ref self):
        self._current[].store[ordering=Ordering.RELEASE](UInt64(0))


def _stream_entry_words(
    mut stream: _Sha256Stream,
    mut chunk: List[UInt8],
    storage_bits: List[UInt64],
) raises ParameterInitializationError:
    for element_index in range(len(storage_bits)):
        if storage_bits[element_index] > UInt64(UInt32.MAX):
            raise ParameterInitializationError.plan_mismatch
    try:
        stream.update_u32_words(chunk, storage_bits, len(storage_bits))
    except _:
        raise ParameterInitializationError.allocation_failed


def _fingerprint(
    entries: List[ParameterRegistryEntry],
) raises ParameterInitializationError -> String:
    var stream = _Sha256Stream()
    var header = List[UInt8](capacity=128)
    var chunk = List[UInt8](length=4096, fill=0)
    for index in range(len(entries)):
        header.clear()
        _append_bytes(header, entries[index].canonical_name())
        header.append(0)
        _append_dimensions(header, entries[index].shape_dimensions())
        header.append(0)
        try:
            stream.update(header, len(header))
        except _:
            raise ParameterInitializationError.allocation_failed
        _stream_entry_words(
            stream, chunk, entries[index]._values._storage_owner[]
        )
    try:
        return stream.finish_hex()
    except _:
        raise ParameterInitializationError.allocation_failed


struct ParameterRegistry(Movable):
    """One complete immutable GRAPH-001 parameter generation."""

    var _entries: List[ParameterRegistryEntry]
    var _parameter_generation_id: String
    var _parameter_fingerprint_sha256: String
    var _generation_validity: _ParameterGenerationValidity

    def __init__(
        out self, var entries: List[ParameterRegistryEntry]
    ) raises ParameterInitializationError:
        var generation_id = _fingerprint(entries)
        self._entries = entries^
        self._parameter_generation_id = generation_id
        self._parameter_fingerprint_sha256 = generation_id
        self._generation_validity = _ParameterGenerationValidity()

    def entry_count(self) -> UInt64:
        return UInt64(len(self._entries))

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def parameter_fingerprint_sha256(self) -> String:
        """Return byte identity independently of the adopted transaction generation."""
        return self._parameter_fingerprint_sha256

    def _adopt_authenticated_generation(
        mut self, generation: String
    ) raises ParameterInitializationError:
        """Caller authenticates the complete state binding before supplying freshness."""
        if not _is_lowercase_sha256(generation):
            raise ParameterInitializationError.plan_mismatch
        var validity = _ParameterGenerationValidity()
        self._generation_validity.invalidate()
        self._generation_validity = validity
        self._parameter_generation_id = generation

    def canonical_name_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> String:
        if logical_index >= self.entry_count():
            raise ParameterInitializationError.index_out_of_range
        return self._entries[Int(logical_index)].canonical_name()

    def shape_dimensions_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> List[UInt64]:
        if logical_index >= self.entry_count():
            raise ParameterInitializationError.index_out_of_range
        return self._entries[Int(logical_index)].shape_dimensions()

    def storage_bits_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> List[UInt64]:
        if logical_index >= self.entry_count():
            raise ParameterInitializationError.index_out_of_range
        return self._entries[Int(logical_index)].storage_bits()

    def logical_bits_at(
        self, parameter_index: UInt64, logical_index: UInt64
    ) raises ParameterInitializationError -> UInt64:
        if parameter_index >= self.entry_count():
            raise ParameterInitializationError.index_out_of_range
        return self._entries[Int(parameter_index)].logical_bits_at(
            logical_index
        )

    def find_storage_bits(
        self, canonical_name: String
    ) raises ParameterInitializationError -> List[UInt64]:
        for index in range(len(self._entries)):
            if self._entries[index].canonical_name() == canonical_name:
                return self._entries[index].storage_bits()
        raise ParameterInitializationError.parameter_not_found

    def retained_view_at(
        self, logical_index: UInt64
    ) raises ParameterInitializationError -> TensorView:
        if logical_index >= self.entry_count():
            raise ParameterInitializationError.index_out_of_range
        return self._entries[Int(logical_index)].retained_view()
