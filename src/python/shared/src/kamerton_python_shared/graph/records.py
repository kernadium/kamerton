"""Common private graph-result fields; native engines retain nominal classes and computations."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import ClassVar, Never, Protocol, Self, cast

from kamerton_python_shared.data_type.storage import identical_view_owners


class CodedEngineError[Code](RuntimeError):
    """Engine-owned typed refusal carrying a closed operation error code."""

    def __init__(self, code: Code, message: str) -> None:
        super().__init__(message)
        self.code = code


class _PublicationRefusal(Protocol):
    def __call__(self, message: str, /) -> Exception: ...


class ImmutableGraphResult:
    """Read-only result interface; native bindings select exact admission and construction."""

    __slots__ = ()
    _immutability_message: ClassVar[str]

    def __setattr__(self, name: str, value: object) -> Never:
        raise AttributeError(self._immutability_message)


class ForwardResultFields[View, Cache](ImmutableGraphResult):
    __slots__ = ()
    _output: View
    _activation_cache: Cache
    _view_type: ClassVar[type[object]]
    _cache_type: ClassVar[type[object]]
    _construction_message: ClassVar[str]
    _boundary_message: ClassVar[str]
    _cache_output_message: ClassVar[str]

    def __init__(self) -> None:
        raise TypeError(self._construction_message)

    @classmethod
    def _create(cls, output: View, activation_cache: Cache) -> Self:
        """Apply each engine's exact native boundary before publishing its own class."""

        if type(output) is not cls._view_type or type(activation_cache) is not cls._cache_type:
            raise TypeError(cls._boundary_message)
        if cast(_OutputCache[View], activation_cache).output is not output:
            raise ValueError(cls._cache_output_message)
        result = object.__new__(cls)
        object.__setattr__(result, "_output", output)
        object.__setattr__(result, "_activation_cache", activation_cache)
        return result

    @property
    def output(self) -> View:
        return self._output

    @property
    def activation_cache(self) -> Cache:
        return self._activation_cache

    def require_retained_cache(
        self, cache_type: type[Cache], refusal: Callable[[], Exception]
    ) -> Cache:
        """Authenticate the retained exact cache and its original output owner only."""

        cache = self.activation_cache
        if (
            type(cache) is not cache_type
            or cast(_OutputCache[View], cache).output is not self.output
        ):
            raise refusal()
        return cache


class _OutputCache[View](Protocol):
    @property
    def output(self) -> View: ...


class BackwardResultFields[View, Registry](ImmutableGraphResult):
    __slots__ = ()
    _loss: View
    _input_gradient: View
    _gradient_registry: Registry

    @property
    def loss(self) -> View:
        return self._loss

    @property
    def input_gradient(self) -> View:
        return self._input_gradient

    @property
    def gradient_registry(self) -> Registry:
        return self._gradient_registry


class ActivationCacheFields[View, Block, Final](ImmutableGraphResult):
    """Borrowed cache values only; native bindings retain validation and one-use authority."""

    __slots__ = ()
    _blocks: tuple[Block, ...]
    _final_normalization: Final
    _input_tensor: View
    _output: View
    _immutability_message = "ActivationCache is immutable"

    @property
    def entries(self) -> tuple[Block | Final, ...]:
        return (*self._blocks, self._final_normalization)

    @property
    def blocks(self) -> tuple[Block, ...]:
        return self._blocks

    @property
    def final_normalization(self) -> Final:
        return self._final_normalization

    @property
    def input_tensor(self) -> View:
        return self._input_tensor

    @property
    def output(self) -> View:
        return self._output


class TrainingStepFields[
    View,
    GradientRegistry: _TrainingGradientSet,
    Parameters: _TrainingParameterSet,
    OptimizerState: _ParameterGeneration,
    Backward: _TrainingBackward,
](ImmutableGraphResult):
    """Borrowed published values sealed after the native type, custody and storage checks."""

    __slots__ = ()
    _output: View
    _loss: View
    _input_gradient: View
    _gradient_registry: GradientRegistry
    _parameters: Parameters
    _optimizer_state: OptimizerState
    _immutability_message = "TrainingStepResult is immutable"
    _view_type: ClassVar[type[object]]
    _backward_type: ClassVar[type[object]]
    _parameter_type: ClassVar[type[object]]
    _state_type: ClassVar[type[object]]
    _gradient_type: ClassVar[type[object] | None]
    _construction_message: ClassVar[str]
    _generation_message: ClassVar[str]
    _publication_message: ClassVar[str]
    _publication_errors: ClassVar[tuple[type[Exception], ...]]
    _publication_refusal: ClassVar[_PublicationRefusal]

    def __init__(self) -> None:
        raise TypeError(self._construction_message)

    @classmethod
    def _create(
        cls,
        output: View,
        backward_result: Backward,
        source_parameter_generation_id: str,
        parameters: Parameters,
        optimizer_state: OptimizerState,
    ) -> Self:
        """Join the exact native types/owners before that backend's final storage check."""

        try:
            gradients = backward_result.gradient_registry
            retained_parameter_views = cls._read_retained_views(optimizer_state)
            parameter_views = tuple(entry.tensor_view for entry in parameters)
            if (
                type(output) is not cls._view_type
                or type(backward_result) is not cls._backward_type
                or type(parameters) is not cls._parameter_type
                or type(optimizer_state) is not cls._state_type
                or type(source_parameter_generation_id) is not str
                or (cls._gradient_type is not None and type(gradients) is not cls._gradient_type)
                or gradients.source_parameter_generation_id != source_parameter_generation_id
                or not matching_training_owners(
                    parameters,
                    optimizer_state,
                    source_parameter_generation_id,
                    (parameter_views, retained_parameter_views),
                )
            ):
                raise ValueError(cls._generation_message)
            cls._authenticate_result_storage(output, backward_result, parameters, optimizer_state)
            result = object.__new__(cls)
            object.__setattr__(result, "_output", output)
            object.__setattr__(result, "_loss", backward_result.loss)
            object.__setattr__(result, "_input_gradient", backward_result.input_gradient)
            object.__setattr__(result, "_gradient_registry", gradients)
            object.__setattr__(result, "_parameters", parameters)
            object.__setattr__(result, "_optimizer_state", optimizer_state)
            return result
        except cls._publication_errors as error:
            raise cls._publication_refusal(cls._publication_message) from error

    @staticmethod
    def _read_retained_views(optimizer_state: OptimizerState, /) -> tuple[View, ...]:
        raise NotImplementedError("native optimizer retains the admitted parameter owners")

    @staticmethod
    def _authenticate_result_storage(
        output: View,
        backward_result: Backward,
        parameters: Parameters,
        optimizer_state: OptimizerState,
    ) -> None:
        raise NotImplementedError("native backend retains its actual final storage checks")

    @property
    def output(self) -> View:
        return self._output

    @property
    def loss(self) -> View:
        return self._loss

    @property
    def input_gradient(self) -> View:
        return self._input_gradient

    @property
    def gradient_registry(self) -> GradientRegistry:
        return self._gradient_registry

    @property
    def parameters(self) -> Parameters:
        return self._parameters

    @property
    def optimizer_state(self) -> OptimizerState:
        return self._optimizer_state


class _ParameterGeneration(Protocol):
    @property
    def parameter_generation_id(self) -> str: ...


class _TrainingEntry[View](Protocol):
    @property
    def tensor_view(self) -> View: ...


class _TrainingParameterSet(_ParameterGeneration, Protocol):
    def __iter__(self) -> Iterator[_TrainingEntry[object]]: ...


class _TrainingGradientSet(Protocol):
    @property
    def source_parameter_generation_id(self) -> str: ...


class _TrainingBackward(Protocol):
    @property
    def gradient_registry(self) -> _TrainingGradientSet: ...

    @property
    def loss(self) -> object: ...

    @property
    def input_gradient(self) -> object: ...


def matching_training_owners(
    parameters: _ParameterGeneration,
    optimizer_state: _ParameterGeneration,
    source_generation: str,
    owners: tuple[tuple[object, ...], tuple[object, ...]],
) -> bool:
    """Join actual generation and retained identities after the native closed-type guards."""

    parameter_views, retained_parameter_views = owners
    return (
        parameters.parameter_generation_id != source_generation
        and parameters.parameter_generation_id == optimizer_state.parameter_generation_id
        and identical_view_owners(parameter_views, retained_parameter_views)
    )


@dataclass(frozen=True, slots=True)
class OutputHeadBackwardRecord[View]:
    normalized_gradient: View
    weight_gradient: View
    bias_gradient: View | None


@dataclass(frozen=True, slots=True)
class SelectedLossBackwardRecord[View]:
    loss: View
    output_gradient: View


@dataclass(frozen=True, slots=True)
class FinalNormalizationBackwardRecord[View]:
    residual_gradient: View
    normalization_scale_gradient: View


@dataclass(frozen=True, slots=True)
class ProjectionBackwardRecord[View]:
    input_gradient: View
    weight_gradient: View


@dataclass(frozen=True, slots=True)
class BlockBackwardRecord[View]:
    block_number: int
    residual_gradient: View
    normalization_scale_gradient: View
    up_projection_weight_gradient: View
    gate_projection_weight_gradient: View
    down_projection_weight_gradient: View


@dataclass(frozen=True, slots=True)
class BlocksBackwardRecord[View, Block]:
    residual_gradient: View
    blocks: tuple[Block, ...]


@dataclass(frozen=True, slots=True)
class InputProjectionBackwardRecord[View]:
    input_gradient: View
    weight_gradient: View


@dataclass(frozen=True, slots=True)
class BackwardComputationRecord[Loss, Head, Normalization, Blocks, Input]:
    selected_loss: Loss
    output_head: Head
    final_normalization: Normalization
    blocks: Blocks
    input_projection: Input


type GraphBackwardComputation[View] = BackwardComputationRecord[
    SelectedLossBackwardRecord[View],
    OutputHeadBackwardRecord[View],
    FinalNormalizationBackwardRecord[View],
    BlocksBackwardRecord[View, BlockBackwardRecord[View]],
    InputProjectionBackwardRecord[View],
]


class _OutputBias(Protocol):
    @property
    def output_bias(self) -> bool: ...


def project_gradient_candidates[View, Candidate, Loss](
    model: _OutputBias,
    computation: BackwardComputationRecord[
        Loss,
        OutputHeadBackwardRecord[View],
        FinalNormalizationBackwardRecord[View],
        BlocksBackwardRecord[View, BlockBackwardRecord[View]],
        InputProjectionBackwardRecord[View],
    ],
    construct_candidate: Callable[[str, View], Candidate],
    refusal: Callable[[str], Exception],
) -> tuple[Candidate, ...]:
    """Project existing owned gradients in registry order; execute no graph or derivative."""

    candidates = [
        construct_candidate("input_projection.weight", computation.input_projection.weight_gradient)
    ]
    for block in computation.blocks.blocks:
        prefix = f"blocks.{block.block_number:08d}."
        candidates.extend(
            (
                construct_candidate(
                    prefix + "normalization_scale", block.normalization_scale_gradient
                ),
                construct_candidate(
                    prefix + "up_projection.weight", block.up_projection_weight_gradient
                ),
                construct_candidate(
                    prefix + "gate_projection.weight", block.gate_projection_weight_gradient
                ),
                construct_candidate(
                    prefix + "down_projection.weight", block.down_projection_weight_gradient
                ),
            )
        )
    candidates.extend(
        (
            construct_candidate(
                "final_normalization.normalization_scale",
                computation.final_normalization.normalization_scale_gradient,
            ),
            construct_candidate(
                "output_projection.weight", computation.output_head.weight_gradient
            ),
        )
    )
    bias_gradient = computation.output_head.bias_gradient
    if model.output_bias:
        if bias_gradient is None:
            raise refusal("configured output bias gradient is absent")
        candidates.append(construct_candidate("output_projection.bias", bias_gradient))
    elif bias_gradient is not None:
        raise refusal("biasless graph produced a bias gradient")
    return tuple(candidates)


def refuse_graph_cache(refusal: Callable[[], Exception]) -> Never:
    """Raise the native stale-cache refusal at the original helper-call boundary."""

    raise refusal()
