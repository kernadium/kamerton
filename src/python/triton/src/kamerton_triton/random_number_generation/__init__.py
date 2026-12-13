"""Project-owned random-number generation."""

from .philox import (
    PhiloxBlock,
    RandomStream,
    StrictNormalSampler,
    WordOffset,
    construct_stream,
    generate_words,
    multiply_binary32_bits,
    philox4x32_10,
    stable_inverse_square_root_bits,
    uniform_conversion_bits,
    uniform_fraction,
)

__all__ = [
    "PhiloxBlock",
    "RandomStream",
    "StrictNormalSampler",
    "WordOffset",
    "construct_stream",
    "generate_words",
    "multiply_binary32_bits",
    "philox4x32_10",
    "stable_inverse_square_root_bits",
    "uniform_conversion_bits",
    "uniform_fraction",
]
