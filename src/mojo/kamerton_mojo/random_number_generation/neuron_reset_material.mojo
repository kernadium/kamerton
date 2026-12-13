"""PRNG-001 strict binary32 neuron reset rows/columns, independent of engine ports."""

from std.collections import List
from std.memory import bitcast
from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.normal_conversion import (
    _indexed_neuron_reset_normal,
)
from kamerton_mojo.random_number_generation.parameter_scale import (
    _inverse_square_root32,
    _multiply_positive_normal32,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)


def neuron_reset_slice_words(
    parameter_seed: UInt64,
    model_width: Int32,
    intermediate_width: Int32,
    block_count: Int32,
    block_number: UInt64,
    intermediate_index: UInt64,
    neuron_reset_generation: UInt32,
    projection_offset: UInt8,
) raises RandomInputError -> List[UInt32]:
    """Return one up/gate row (offset 0/1) or down column (offset 2).

    Addressing uses the original full-matrix element indices, not slice-local
    indices. Each sample and scaling multiplication uses the settled FP32 stores.
    """
    if model_width <= 0 or intermediate_width <= 0 or block_count <= 0:
        raise RandomInputError.parameter_scale_input_not_positive
    if (
        block_number >= UInt64(block_count)
        or intermediate_index >= UInt64(intermediate_width)
        or projection_offset > UInt8(2)
    ):
        raise RandomInputError.strict_normal_math_input_invalid
    var ordinal = (
        UInt64(1) + UInt64(3) * block_number + UInt64(projection_offset)
    )
    var scale: Float32
    if projection_offset == UInt8(2):
        scale = _multiply_positive_normal32(
            _inverse_square_root32(intermediate_width),
            _inverse_square_root32(block_count),
        )
    else:
        scale = _inverse_square_root32(model_width)
    var math = _StrictNormalMath()
    var words = List[UInt32](capacity=Int(model_width))
    for model_index in range(Int(model_width)):
        var element = intermediate_index * UInt64(model_width) + UInt64(
            model_index
        )
        if projection_offset == UInt8(2):
            element = (
                UInt64(model_index) * UInt64(intermediate_width)
                + intermediate_index
            )
        var normal = _indexed_neuron_reset_normal(
            parameter_seed, ordinal, element, neuron_reset_generation, math
        )
        words.append(bitcast[DType.uint32](math.multiply32(normal, scale)))
    return words^
