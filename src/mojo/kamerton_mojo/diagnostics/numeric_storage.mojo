"""Owned diagnostic numeric storage; original contracts unchanged."""

from std.collections import (
    List,
)
from std.math import (
    isfinite,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticLevel,
)


@fieldwise_init
struct DiagnosticSubject(Equatable, ImplicitlyCopyable):
    var _level: DiagnosticLevel
    var _primary_ordinal: Int32
    var _member_ordinal: Int32

    @staticmethod
    def neuron(block_number: Int32, neuron_index: Int32) -> Self:
        return Self(DiagnosticLevel.per_neuron, block_number, neuron_index)

    @staticmethod
    def weight_block(parameter_index: Int32, block_ordinal: Int32) -> Self:
        return Self(
            DiagnosticLevel.per_weight_block, parameter_index, block_ordinal
        )

    @staticmethod
    def layer(layer_ordinal: Int32) -> Self:
        return Self(DiagnosticLevel.per_layer, layer_ordinal, -1)

    def level(self) -> DiagnosticLevel:
        return self._level

    def primary_ordinal(self) -> Int32:
        return self._primary_ordinal

    def member_ordinal(self) raises DiagnosticError -> Int32:
        if self._level == DiagnosticLevel.per_layer:
            raise DiagnosticError.invalid_formula_result
        return self._member_ordinal

    def canonical_identity(self) -> String:
        var identity = (
            self._level.identifier() + ":" + String(self._primary_ordinal)
        )
        if self._level != DiagnosticLevel.per_layer:
            identity += ":" + String(self._member_ordinal)
        return identity


struct DiagnosticNumericSeries(Movable):
    """Immutable nonempty finite binary64 snapshot values."""

    var _values: List[Float64]

    def __init__(out self, values: List[Float64]) raises DiagnosticError:
        if len(values) == 0:
            raise DiagnosticError.invalid_snapshot_value
        for value in values:
            if not isfinite(value):
                raise DiagnosticError.invalid_snapshot_value
        self._values = values.copy()

    def copy(self) raises DiagnosticError -> Self:
        return Self(self._values)

    def count(self) -> UInt64:
        return UInt64(len(self._values))

    def value_at(self, index: UInt64) raises DiagnosticError -> Float64:
        if index >= self.count():
            raise DiagnosticError.invalid_snapshot_shape
        return self._values[Int(index)]


struct DiagnosticNumericMatrix(Movable):
    """Immutable row-major finite matrix with explicit positive extents."""

    var _row_count: UInt64
    var _column_count: UInt64
    var _values: DiagnosticNumericSeries

    def __init__(
        out self,
        row_count: UInt64,
        column_count: UInt64,
        values: List[Float64],
    ) raises DiagnosticError:
        if (
            row_count == 0
            or column_count == 0
            or row_count > UInt64.MAX // column_count
            or row_count * column_count != UInt64(len(values))
        ):
            raise DiagnosticError.invalid_snapshot_shape
        self._row_count = row_count
        self._column_count = column_count
        self._values = DiagnosticNumericSeries(values)

    def copy(self) raises DiagnosticError -> Self:
        var values = List[Float64](capacity=Int(self._values.count()))
        for index in range(Int(self._values.count())):
            values.append(self._values.value_at(UInt64(index)))
        return Self(self._row_count, self._column_count, values)

    def row_count(self) -> UInt64:
        return self._row_count

    def column_count(self) -> UInt64:
        return self._column_count

    def value_at(
        self, row_index: UInt64, column_index: UInt64
    ) raises DiagnosticError -> Float64:
        if row_index >= self._row_count or column_index >= self._column_count:
            raise DiagnosticError.invalid_snapshot_shape
        return self._values.value_at(
            row_index * self._column_count + column_index
        )

    def values(self) raises DiagnosticError -> DiagnosticNumericSeries:
        return self._values.copy()
