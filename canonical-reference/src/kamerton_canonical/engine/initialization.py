"""PRNG-001 assignment of initial values to the ordered GRAPH-001 registry."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, assert_never, final

import numpy as np

from ..configuration import AuthenticatedInitializationInput, ModelConfiguration
from ..configuration.initialization_input import _revalidate_initialization_input
from ..data_type import FloatTensor, ParameterMap
from ..random_number_generation import (
    CanonicalNormalMath,
    NormalMath,
    RandomInputError,
    explicit_neuron_reset_address,
    explicit_neuron_reset_normal_conversion,
    normal_conversion,
)
from .initialization_scale import effective_scale
from .registry import ParameterSpec, block_prefix, parameter_specs, validate_parameters

_MAXIMUM_UNSIGNED_64: Final = 0xFFFF_FFFF_FFFF_FFFF


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetSliceAddress:
    """Identify one PRNG-owned reset coordinate without selecting a wire representation."""

    block_number: int
    intermediate_index: int
    neuron_reset_generation: int


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetWeightSlices:
    """Carry one complete privately materialized block-intermediate reset candidate."""

    slice_address: NeuronResetSliceAddress
    up_projection_row: FloatTensor
    gate_projection_row: FloatTensor
    down_projection_column: FloatTensor


def _checked_graph_index(value: int, maximum: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RandomInputError(f"{name} must be an unsigned integer")
    if not 0 <= value <= maximum:
        raise RandomInputError(f"{name} is out of range")
    return value


def _checked_block_number(configuration: ModelConfiguration, spec: ParameterSpec) -> int:
    if spec.block_number is None or not 0 <= spec.block_number < configuration.block_count:
        raise ValueError(f"{spec.name} has an out-of-range block number")
    return spec.block_number


def random_matrix_ordinal(configuration: ModelConfiguration, spec: ParameterSpec) -> int:
    """Return a PRNG-001 ordinal for a GRAPH-001 random matrix or refuse an invalid parameter."""

    match spec.role:
        case "input_projection_weight":
            return 0
        case "output_projection_weight":
            return 1 + 3 * configuration.block_count
        case "block_up_projection_weight":
            return 1 + 3 * _checked_block_number(configuration, spec)
        case "block_gate_projection_weight":
            return 2 + 3 * _checked_block_number(configuration, spec)
        case "block_down_projection_weight":
            return 3 + 3 * _checked_block_number(configuration, spec)
        case "block_normalization_scale" | "final_normalization_scale" | "output_projection_bias":
            raise ValueError(f"{spec.name} is not a random GRAPH-001 matrix")
        case unreachable:
            assert_never(unreachable)


def _random_matrix(
    configuration: ModelConfiguration,
    parameter_seed: int,
    spec: ParameterSpec,
    normal_math: NormalMath,
) -> FloatTensor:
    ordinal = random_matrix_ordinal(configuration, spec)
    scale = effective_scale(configuration, spec)
    element_count = int(np.prod(spec.shape, dtype=np.int64))
    flat = np.fromiter(
        (
            np.float32(
                np.float32(
                    normal_conversion(
                        key=parameter_seed,
                        random_matrix_ordinal=ordinal,
                        element_index=element_index,
                        normal_math=normal_math,
                    )
                )
                * scale
            )
            for element_index in range(element_count)
        ),
        dtype=np.float32,
        count=element_count,
    )
    return flat.reshape(spec.shape)


def _initialize_parameter(
    configuration: ModelConfiguration,
    parameter_seed: int,
    spec: ParameterSpec,
    normal_math: NormalMath,
) -> FloatTensor:
    match spec.kind:
        case "matrix_weight":
            return _random_matrix(configuration, parameter_seed, spec, normal_math)
        case "normalization_scale":
            return np.ones(spec.shape, dtype=np.float32)
        case "bias":
            return np.zeros(spec.shape, dtype=np.float32)
        case unreachable:
            assert_never(unreachable)


def initialize_parameters(
    configuration: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
) -> Mapping[str, FloatTensor]:
    """Return parameters from one separately authenticated seed and strict PRNG sampler."""

    checked_input = _revalidate_initialization_input(initialization_input)
    parameter_seed = checked_input.parameter_seed
    normal_math = CanonicalNormalMath()
    initialized: ParameterMap = {
        spec.name: _initialize_parameter(configuration, parameter_seed, spec, normal_math)
        for spec in parameter_specs(configuration)
    }
    return validate_parameters(configuration, initialized)


def _neuron_reset_elements(
    *,
    sample: Callable[[int, int], float],
    random_matrix_ordinal_value: int,
    element_indices: tuple[int, ...],
    scale: np.float32,
) -> FloatTensor:
    return np.fromiter(
        (
            np.float32(np.float32(sample(random_matrix_ordinal_value, element_index)) * scale)
            for element_index in element_indices
        ),
        dtype=np.float32,
        count=len(element_indices),
    )


def _materialize_neuron_reset_weights_from_seed(
    *,
    configuration: ModelConfiguration,
    parameter_seed: int,
    slice_address: NeuronResetSliceAddress,
) -> NeuronResetWeightSlices:
    """Build reset slices from a seed already authenticated by its owning boundary."""

    if type(slice_address) is not NeuronResetSliceAddress:
        raise RandomInputError("slice_address must be a NeuronResetSliceAddress")
    if type(parameter_seed) is not int or not 0 <= parameter_seed <= _MAXIMUM_UNSIGNED_64:
        raise RandomInputError("parameter_seed must be an unsigned 64-bit integer")
    checked_block = _checked_graph_index(
        slice_address.block_number, configuration.block_count - 1, "block_number"
    )
    checked_intermediate = _checked_graph_index(
        slice_address.intermediate_index,
        configuration.intermediate_width - 1,
        "intermediate_index",
    )
    explicit_neuron_reset_address(
        neuron_reset_generation=slice_address.neuron_reset_generation,
        random_matrix_ordinal=1,
        element_index=0,
        sampler_attempt=0,
    )
    normal_math = CanonicalNormalMath()

    def sample(random_matrix_ordinal_value: int, element_index: int) -> float:
        return explicit_neuron_reset_normal_conversion(
            key=parameter_seed,
            neuron_reset_generation=slice_address.neuron_reset_generation,
            random_matrix_ordinal=random_matrix_ordinal_value,
            element_index=element_index,
            normal_math=normal_math,
        )

    prefix = block_prefix(checked_block)
    specs = {spec.name: spec for spec in parameter_specs(configuration)}
    up_spec = specs[f"{prefix}.up_projection.weight"]
    gate_spec = specs[f"{prefix}.gate_projection.weight"]
    down_spec = specs[f"{prefix}.down_projection.weight"]
    row_indices = tuple(
        checked_intermediate * configuration.model_width + model_index
        for model_index in range(configuration.model_width)
    )
    column_indices = tuple(
        model_index * configuration.intermediate_width + checked_intermediate
        for model_index in range(configuration.model_width)
    )
    up_row = _neuron_reset_elements(
        sample=sample,
        random_matrix_ordinal_value=random_matrix_ordinal(configuration, up_spec),
        element_indices=row_indices,
        scale=effective_scale(configuration, up_spec),
    )
    gate_row = _neuron_reset_elements(
        sample=sample,
        random_matrix_ordinal_value=random_matrix_ordinal(configuration, gate_spec),
        element_indices=row_indices,
        scale=effective_scale(configuration, gate_spec),
    )
    down_column = _neuron_reset_elements(
        sample=sample,
        random_matrix_ordinal_value=random_matrix_ordinal(configuration, down_spec),
        element_indices=column_indices,
        scale=effective_scale(configuration, down_spec),
    )
    return NeuronResetWeightSlices(
        slice_address=NeuronResetSliceAddress(
            block_number=checked_block,
            intermediate_index=checked_intermediate,
            neuron_reset_generation=slice_address.neuron_reset_generation,
        ),
        up_projection_row=up_row,
        gate_projection_row=gate_row,
        down_projection_column=down_column,
    )


def materialize_neuron_reset_weights(
    *,
    configuration: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    slice_address: NeuronResetSliceAddress,
) -> NeuronResetWeightSlices:
    """Build reset slices from the separately authenticated initialization seed."""

    checked_input = _revalidate_initialization_input(initialization_input)
    return _materialize_neuron_reset_weights_from_seed(
        configuration=configuration,
        parameter_seed=checked_input.parameter_seed,
        slice_address=slice_address,
    )
