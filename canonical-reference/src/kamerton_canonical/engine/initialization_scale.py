"""PRNG-001 H_FANIN/D1 scale mapping for engine initialization."""

import numpy as np

from ..configuration import ModelConfiguration
from ..data_type import binary32
from .registry import ParameterSpec


def effective_scale(configuration: ModelConfiguration, spec: ParameterSpec) -> np.float32:
    """Return the PRNG-001 H_FANIN/D1 effective binary32 scale for a random matrix."""

    match spec.role:
        case "input_projection_weight":
            base_bits = binary32.stable_inverse_square_root_bits(configuration.input_width)
        case "block_up_projection_weight" | "block_gate_projection_weight":
            base_bits = binary32.stable_inverse_square_root_bits(configuration.model_width)
        case "block_down_projection_weight":
            base_bits = binary32.stable_inverse_square_root_bits(configuration.intermediate_width)
            depth_bits = binary32.stable_inverse_square_root_bits(configuration.block_count)
            base_bits = binary32.multiply_binary32_bits(base_bits, depth_bits)
        case "output_projection_weight":
            base_bits = binary32.stable_inverse_square_root_bits(configuration.model_width)
        case "block_normalization_scale" | "final_normalization_scale" | "output_projection_bias":
            raise ValueError(f"{spec.name} has no random-matrix scale")
    return np.float32(binary32.binary32_from_bits(base_bits))


__all__ = ["effective_scale"]
