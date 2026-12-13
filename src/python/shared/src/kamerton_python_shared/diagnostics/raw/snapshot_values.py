"""Common immutable diagnostic value custody, with caller-owned DTO types and refusals."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True, slots=True)
class EngineSnapshotMaterialFields[Series, NeuronSignal, LayerSignal, Matrix]:
    configuration_sha256: str
    generation: str
    batch_identity: str | None
    parameters: tuple[Series, ...]
    gradients: tuple[Series | None, ...]
    losses: Series | None
    neurons: tuple[tuple[int, NeuronSignal, Matrix], ...]
    layers: tuple[tuple[int, LayerSignal, Matrix], ...]


def matching_signal[Signal, Matrix](
    values: tuple[tuple[int, Signal, Matrix], ...], ordinal: int, signal: Signal
) -> Matrix | None:
    """Return the first exact coordinate/signal match from the retained native snapshot."""

    return next(
        (
            matrix
            for index, observed_signal, matrix in values
            if (index, observed_signal) == (ordinal, signal)
        ),
        None,
    )


class ReadOnlyDiagnosticSnapshotIdentity(Protocol):
    """Common readonly identity fields; native evidence access remains consumer-owned."""

    @property
    def configuration_sha256(self) -> str: ...

    @property
    def parameter_generation_id(self) -> str: ...

    @property
    def snapshot_identity_sha256(self) -> str: ...


class DiagnosticEngineEvidencePort[Series, Matrix, NeuronSignal, LayerSignal](
    ReadOnlyDiagnosticSnapshotIdentity, Protocol
):
    """One readonly evidence access contract, specialized by each native DTO binding."""

    def parameter(self, parameter_index: int) -> Series | None: ...

    def parameter_gradient(self, parameter_index: int) -> Series | None: ...

    def per_sample_losses(self) -> Series | None: ...

    def neuron_signal(self, block_number: int, signal: NeuronSignal) -> Matrix | None: ...

    def layer_signal(self, layer_ordinal: int, signal: LayerSignal) -> Matrix | None: ...


class DiagnosticOptimizerEvidencePort[Series, ParameterSnapshot](
    ReadOnlyDiagnosticSnapshotIdentity, Protocol
):
    """One readonly optimizer evidence contract; no writable state or execution authority."""

    @property
    def optimizer_variant_id(self) -> str: ...

    def first_moment_codebook(self) -> Series | None: ...

    def parameter_state(self, parameter_index: int) -> ParameterSnapshot | None: ...


class ImmutableNumericSeriesValues:
    """Share only sequence access, not a constructor or evidence admission."""

    __slots__ = ()
    values: tuple[float, ...]

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, index: int) -> float:
        return self.values[index]


def require_numeric_series_values(
    values: tuple[float, ...], messages: tuple[str, str], refusal: Callable[[str], Exception]
) -> None:
    """Validate immutable series in admission order, with consumer-owned refusal text."""

    if type(values) is not tuple or not values:
        raise refusal(messages[0])
    if any(type(value) is not float or not math.isfinite(value) for value in values):
        raise refusal(messages[1])


def matrix_value_at(
    values: ImmutableNumericSeriesValues,
    extents: tuple[int, int],
    coordinate: tuple[int, int],
    refusal_message: str,
    refusal: Callable[[str], Exception],
) -> float:
    """Use the one row-major indexing rule after native matrix admission."""

    row_count, column_count = extents
    row_index, column_index = coordinate
    if not 0 <= row_index < row_count or not 0 <= column_index < column_count:
        raise refusal(refusal_message)
    return values[row_index * column_count + column_index]


def matrix_values_match(
    row_count: int,
    column_count: int,
    values: ImmutableNumericSeriesValues,
    series_type: type[ImmutableNumericSeriesValues],
) -> bool:
    """Retain exact scalar/type checks before inspecting the row-major extent."""

    return (
        type(row_count) is int
        and type(column_count) is int
        and row_count > 0
        and column_count > 0
        and type(values) is series_type
        and len(values) == row_count * column_count
    )


class _OptimizerSnapshotValues[Series: ImmutableNumericSeriesValues](Protocol):
    @property
    def first_moment(self) -> Series: ...

    @property
    def second_moment(self) -> Series: ...

    @property
    def first_beta_product(self) -> Series: ...

    @property
    def second_beta_product(self) -> Series: ...

    @property
    def uses_blockwise_q8(self) -> bool: ...


def require_optimizer_snapshot_values[Series: ImmutableNumericSeriesValues](
    snapshot: _OptimizerSnapshotValues[Series],
    series_type: type[Series],
    error_type: Callable[[str], Exception],
    messages: tuple[str, str, str, str],
) -> None:
    """Share identical raw-value requirements, retaining each existing error message."""

    fields = (
        snapshot.first_moment,
        snapshot.second_moment,
        snapshot.first_beta_product,
        snapshot.second_beta_product,
    )
    if any(type(value) is not series_type for value in fields):
        raise error_type(messages[0])
    if len({len(value) for value in fields}) != 1:
        raise error_type(messages[1])
    if any(value < 0.0 for value in snapshot.second_moment.values):
        raise error_type("diagnostic second moments must be nonnegative")
    if any(
        not 0.0 <= value <= 1.0
        for product in (snapshot.first_beta_product, snapshot.second_beta_product)
        for value in product.values
    ):
        raise error_type(messages[3])
    if type(snapshot.uses_blockwise_q8) is not bool:
        raise error_type(messages[2])
