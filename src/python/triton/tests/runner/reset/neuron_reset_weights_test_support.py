"""Model and coordinate builders shared by python_triton neuron-reset-weight tests."""

from kamerton_triton.configuration import ModelConfiguration
from kamerton_triton.engine.parameters.neuron_reset_weights import NeuronResetCoordinate

# contract: PRNG-001 address_map key is an unsigned 64-bit value.
MAXIMUM_SEED = 0xFFFF_FFFF_FFFF_FFFF

# (model_width, intermediate_width, block_count)
type Dimensions = tuple[int, int, int]
# (block_number, intermediate_index, neuron_reset_generation)
type Coordinate = tuple[int, int, int]


def reset_model(dimensions: Dimensions) -> ModelConfiguration:
    """Build one GRAPH-001 model with the given reset-relevant widths and depth."""

    model_width, intermediate_width, block_count = dimensions
    return ModelConfiguration(
        input_width=2,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=block_count,
        output_width=2,
        output_bias=True,
        rms_epsilon=1.0e-6,
    )


def reset_coordinate(values: Coordinate) -> NeuronResetCoordinate:
    """Build one typed reset coordinate from (block, neuron, generation)."""

    block_number, intermediate_index, generation = values
    return NeuronResetCoordinate(
        block_number=block_number,
        intermediate_index=intermediate_index,
        neuron_reset_generation=generation,
    )
