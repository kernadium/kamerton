"""Diagnostic host projections over native read-only captures; no producing computation."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol


class _MatrixDimensions(Protocol):
    @property
    def row_count(self) -> int: ...

    @property
    def column_count(self) -> int: ...


def require_captured_matrix_shape(
    matrix: _MatrixDimensions,
    expected: tuple[int, int],
    refusal: Callable[[str], Exception],
    message: str,
) -> None:
    """Check actual captured dimensions; native callers bind their precise refusal."""

    if (matrix.row_count, matrix.column_count) != expected:
        raise refusal(message)


class _BlockSignals[View](Protocol):
    @property
    def gated_activation(self) -> View: ...

    @property
    def gate_projection(self) -> View: ...

    @property
    def next_residual_stream(self) -> View: ...


class _FinalNormalizationSignals[View](Protocol):
    @property
    def normalized(self) -> View: ...


class _CacheSignals[View](Protocol):
    @property
    def blocks(self) -> tuple[_BlockSignals[View], ...]: ...

    @property
    def final_normalization(self) -> _FinalNormalizationSignals[View]: ...


@dataclass(frozen=True, slots=True)
class CacheSignalCapture[View, Matrix, NeuronSignal, LayerSignal]:
    capture_matrix: Callable[[View], Matrix]
    require_shape: Callable[[Matrix, tuple[int, int], str], None]
    signals: tuple[tuple[NeuronSignal, NeuronSignal], LayerSignal]

    def capture(
        self,
        cache: _CacheSignals[View],
        shapes: tuple[Callable[[], tuple[int, int]], Callable[[], tuple[int, int]]],
        layer_count: int,
    ) -> tuple[
        tuple[tuple[int, NeuronSignal, Matrix], ...],
        tuple[tuple[int, LayerSignal, Matrix], ...],
    ]:
        """Capture each actual native field before its shape check, in original block order."""

        neuron_shape, layer_shape = shapes
        (activation_signal, gate_signal), layer_signal = self.signals
        neurons: list[tuple[int, NeuronSignal, Matrix]] = []
        layers: list[tuple[int, LayerSignal, Matrix]] = []
        for ordinal, block in enumerate(cache.blocks):
            activation = self.capture_matrix(block.gated_activation)
            gate = self.capture_matrix(block.gate_projection)
            layer = self.capture_matrix(block.next_residual_stream)
            self.require_shape(activation, neuron_shape(), "activation")
            self.require_shape(gate, neuron_shape(), "gate")
            self.require_shape(layer, layer_shape(), "layer")
            neurons.extend(
                (
                    (ordinal, activation_signal, activation),
                    (ordinal, gate_signal, gate),
                )
            )
            layers.append((ordinal, layer_signal, layer))
        final = self.capture_matrix(cache.final_normalization.normalized)
        self.require_shape(final, layer_shape(), "final activation")
        layers.append((layer_count, layer_signal, final))
        return tuple(neurons), tuple(layers)


class _ParameterRegistry[Entry](Protocol):
    @property
    def parameter_generation_id(self) -> str: ...

    def __iter__(self) -> Iterator[Entry]: ...


class _GradientRegistry[Entry](Iterable[Entry], Protocol):
    @property
    def source_parameter_generation_id(self) -> str: ...

    def __len__(self) -> int: ...


@dataclass(frozen=True, slots=True)
class GradientSignalCapture[Parameter, Gradient, Series]:
    gradient_type: type[object]
    same_parameter: Callable[[Parameter, Gradient], bool]
    same_shape: Callable[[Parameter, Gradient], bool]
    capture_series: Callable[[Gradient], Series]
    refusal: Callable[[str], Exception]
    messages: tuple[str, str]

    def capture(
        self,
        parameters: _ParameterRegistry[Parameter],
        gradients: _GradientRegistry[Gradient] | None,
        parameter_count: int,
    ) -> tuple[Series | None, ...]:
        """Authenticate exact registry type/generation before named native capture."""

        if gradients is None:
            return (None,) * parameter_count
        if (
            type(gradients) is not self.gradient_type
            or gradients.source_parameter_generation_id != parameters.parameter_generation_id
            or len(gradients) != parameter_count
        ):
            raise self.refusal(self.messages[0])
        captured: list[Series] = []
        for parameter, gradient in zip(parameters, gradients, strict=True):
            if not self.same_parameter(parameter, gradient) or not self.same_shape(
                parameter, gradient
            ):
                raise self.refusal(self.messages[1])
            captured.append(self.capture_series(gradient))
        return tuple(captured)
