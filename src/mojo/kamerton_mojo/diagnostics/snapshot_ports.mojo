"""Owned diagnostic snapshot ports; original contracts unchanged."""

from std.collections import (
    List,
)
from kamerton_mojo.diagnostics.errors import (
    DiagnosticError,
)
from kamerton_mojo.diagnostics.types import (
    DiagnosticNeuronSignal,
    DiagnosticLayerSignal,
)
from kamerton_mojo.diagnostics.numeric_storage import (
    DiagnosticNumericSeries,
    DiagnosticNumericMatrix,
)


struct DiagnosticOptimizerParameterSnapshot(Movable):
    """Raw logical Adam evidence for one parameter."""

    var _first_moment: DiagnosticNumericSeries
    var _second_moment: DiagnosticNumericSeries
    var _first_beta_product: DiagnosticNumericSeries
    var _second_beta_product: DiagnosticNumericSeries
    var _uses_blockwise_q8: Bool

    def __init__(
        out self,
        first_moment: List[Float64],
        second_moment: List[Float64],
        first_beta_product: List[Float64],
        second_beta_product: List[Float64],
        uses_blockwise_q8: Bool,
    ) raises DiagnosticError:
        var count = len(first_moment)
        if (
            len(second_moment) != count
            or len(first_beta_product) != count
            or len(second_beta_product) != count
        ):
            raise DiagnosticError.invalid_optimizer_state
        for index in range(count):
            if (
                second_moment[index] < 0.0
                or first_beta_product[index] < 0.0
                or first_beta_product[index] > 1.0
                or second_beta_product[index] < 0.0
                or second_beta_product[index] > 1.0
            ):
                raise DiagnosticError.invalid_optimizer_state
        self._first_moment = DiagnosticNumericSeries(first_moment)
        self._second_moment = DiagnosticNumericSeries(second_moment)
        self._first_beta_product = DiagnosticNumericSeries(first_beta_product)
        self._second_beta_product = DiagnosticNumericSeries(second_beta_product)
        self._uses_blockwise_q8 = uses_blockwise_q8

    def copy(self) raises DiagnosticError -> Self:
        var first = List[Float64](capacity=Int(self._first_moment.count()))
        var second = List[Float64](capacity=Int(self._second_moment.count()))
        var first_product = List[Float64](
            capacity=Int(self._first_moment.count())
        )
        var second_product = List[Float64](
            capacity=Int(self._first_moment.count())
        )
        for index in range(Int(self._first_moment.count())):
            first.append(self._first_moment.value_at(UInt64(index)))
            second.append(self._second_moment.value_at(UInt64(index)))
            first_product.append(
                self._first_beta_product.value_at(UInt64(index))
            )
            second_product.append(
                self._second_beta_product.value_at(UInt64(index))
            )
        return Self(
            first,
            second,
            first_product,
            second_product,
            self._uses_blockwise_q8,
        )

    def first_moment(self) raises DiagnosticError -> DiagnosticNumericSeries:
        return self._first_moment.copy()

    def second_moment(self) raises DiagnosticError -> DiagnosticNumericSeries:
        return self._second_moment.copy()

    def first_beta_product(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        return self._first_beta_product.copy()

    def second_beta_product(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        return self._second_beta_product.copy()

    def uses_blockwise_q8(self) -> Bool:
        return self._uses_blockwise_q8


trait ReadOnlyDiagnosticEngineSnapshot:
    """Diagnostics-owned port exposing only immutable authenticated evidence."""

    def configuration_sha256(self) raises DiagnosticError -> String:
        ...

    def parameter_generation_id(self) raises DiagnosticError -> String:
        ...

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        ...

    def has_parameter_gradient(self, parameter_index: UInt64) -> Bool:
        ...

    def parameter_gradient(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        ...

    def has_per_sample_losses(self) -> Bool:
        ...

    def per_sample_losses(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        ...

    def has_layer_signal(
        self, layer_ordinal: Int32, signal: DiagnosticLayerSignal
    ) -> Bool:
        ...

    def layer_signal(
        self, layer_ordinal: Int32, signal: DiagnosticLayerSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        ...

    def has_neuron_signal(
        self, block_number: Int32, signal: DiagnosticNeuronSignal
    ) -> Bool:
        ...

    def neuron_signal(
        self, block_number: Int32, signal: DiagnosticNeuronSignal
    ) raises DiagnosticError -> DiagnosticNumericMatrix:
        ...

    def has_parameter(self, parameter_index: UInt64) -> Bool:
        ...

    def parameter(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        ...


trait ReadOnlyDiagnosticOptimizerSnapshot:
    """Diagnostics-owned port exposing decoded immutable optimizer evidence."""

    def is_present(self) -> Bool:
        ...

    def configuration_sha256(self) raises DiagnosticError -> String:
        ...

    def optimizer_variant_id(self) raises DiagnosticError -> String:
        ...

    def parameter_generation_id(self) raises DiagnosticError -> String:
        ...

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        ...

    def has_first_moment_codebook(self) -> Bool:
        ...

    def first_moment_codebook(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        ...

    def has_parameter_state(self, parameter_index: UInt64) -> Bool:
        ...

    def parameter_state(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
        ...


struct AbsentDiagnosticOptimizerSnapshot(ReadOnlyDiagnosticOptimizerSnapshot):
    """Explicit absence variant; no nullable or silently omitted optimizer data."""

    var _present: Bool

    def __init__(out self):
        self._present = False

    def is_present(self) -> Bool:
        return self._present

    def configuration_sha256(self) raises DiagnosticError -> String:
        raise DiagnosticError.snapshot_source_refused

    def optimizer_variant_id(self) raises DiagnosticError -> String:
        raise DiagnosticError.snapshot_source_refused

    def parameter_generation_id(self) raises DiagnosticError -> String:
        raise DiagnosticError.snapshot_source_refused

    def snapshot_identity_sha256(self) raises DiagnosticError -> String:
        raise DiagnosticError.snapshot_source_refused

    def has_first_moment_codebook(self) -> Bool:
        return False

    def first_moment_codebook(
        self,
    ) raises DiagnosticError -> DiagnosticNumericSeries:
        raise DiagnosticError.snapshot_source_refused

    def has_parameter_state(self, parameter_index: UInt64) -> Bool:
        _ = parameter_index
        return False

    def parameter_state(
        self, parameter_index: UInt64
    ) raises DiagnosticError -> DiagnosticOptimizerParameterSnapshot:
        _ = parameter_index
        raise DiagnosticError.snapshot_source_refused
