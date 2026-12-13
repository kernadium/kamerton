"""Registered PRNG-001 streams, exact Philox words, and frozen conversions."""

from .errors import NormalSamplerWindowExhaustedError, RandomInputError
from .normal import (
    DiagnosticNormalMath,
    NormalMath,
    explicit_neuron_reset_address,
    explicit_neuron_reset_normal_conversion,
    normal_address,
    normal_conversion,
)
from .philox import philox4x32_10
from .stream import RandomStream, construct_stream, decode_word_offset, generate_words
from .strict_normal_math import CanonicalNormalMath
from .uniform import binary32_bits, uniform_fraction

__all__ = [
    "CanonicalNormalMath",
    "DiagnosticNormalMath",
    "NormalMath",
    "NormalSamplerWindowExhaustedError",
    "RandomInputError",
    "RandomStream",
    "binary32_bits",
    "construct_stream",
    "decode_word_offset",
    "explicit_neuron_reset_address",
    "explicit_neuron_reset_normal_conversion",
    "generate_words",
    "normal_address",
    "normal_conversion",
    "philox4x32_10",
    "uniform_fraction",
]
