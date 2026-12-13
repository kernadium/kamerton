"""Closed GRAPH-001 model configuration and checked inventory arithmetic."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final, final

from .errors import ModelConfigurationError

_MAXIMUM_DIMENSION: Final = 2_147_483_647
_MAXIMUM_BLOCK_COUNT: Final = 100_000_000
_MAXIMUM_UNSIGNED_64: Final = 0xFFFF_FFFF_FFFF_FFFF
_BINARY32_BYTE_COUNT: Final = 4


def _require_dimension(value: int, name: str, maximum: int = _MAXIMUM_DIMENSION) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise ModelConfigurationError(f"{name} must be an integer in [1,{maximum}]")
    return value


def _checked_multiply(left: int, right: int, *, role: str) -> int:
    if left > _MAXIMUM_UNSIGNED_64 // right:
        raise ModelConfigurationError(f"{role} overflows unsigned 64-bit arithmetic")
    return left * right


def _checked_add(left: int, right: int, *, role: str) -> int:
    if left > _MAXIMUM_UNSIGNED_64 - right:
        raise ModelConfigurationError(f"{role} overflows unsigned 64-bit arithmetic")
    return left + right


def _validate_parameter_arithmetic(configuration: ModelConfiguration) -> None:
    input_projection = _checked_multiply(
        configuration.model_width,
        configuration.input_width,
        role="input projection scalar count",
    )
    block_matrix = _checked_multiply(
        configuration.model_width,
        configuration.intermediate_width,
        role="one block projection scalar count",
    )
    block_matrices = _checked_multiply(
        block_matrix,
        3,
        role="one block matrix scalar count",
    )
    all_block_matrices = _checked_multiply(
        block_matrices,
        configuration.block_count,
        role="all block matrix scalar count",
    )
    output_projection = _checked_multiply(
        configuration.output_width,
        configuration.model_width,
        role="output projection scalar count",
    )
    normalization_scale_count = _checked_multiply(
        configuration.model_width,
        configuration.block_count + 1,
        role="normalization scale scalar count",
    )
    total_scalar_count = input_projection
    for role, scalar_count in (
        ("block matrices", all_block_matrices),
        ("output projection", output_projection),
        ("normalization scales", normalization_scale_count),
        ("output bias", configuration.output_width if configuration.output_bias else 0),
    ):
        total_scalar_count = _checked_add(
            total_scalar_count,
            scalar_count,
            role=f"parameter scalar count after {role}",
        )
    _checked_multiply(
        total_scalar_count,
        _BINARY32_BYTE_COUNT,
        role="fp32 master parameter byte count",
    )


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ModelConfiguration:
    """Represent exactly the seven immutable GRAPH-001 architecture values."""

    input_width: int
    model_width: int
    intermediate_width: int
    block_count: int
    output_width: int
    output_bias: bool
    rms_epsilon: float

    def __post_init__(self) -> None:
        _require_dimension(self.input_width, "input_width")
        _require_dimension(self.model_width, "model_width")
        _require_dimension(self.intermediate_width, "intermediate_width")
        _require_dimension(self.block_count, "block_count", _MAXIMUM_BLOCK_COUNT)
        _require_dimension(self.output_width, "output_width")
        if type(self.output_bias) is not bool:
            raise ModelConfigurationError("output_bias must be an exact boolean")
        if type(self.rms_epsilon) is not float:
            raise ModelConfigurationError("rms_epsilon must be an exact finite float")
        if not math.isfinite(self.rms_epsilon) or self.rms_epsilon <= 0.0:
            raise ModelConfigurationError("rms_epsilon must be finite and greater than zero")
        _validate_parameter_arithmetic(self)


def _revalidate_model_configuration(value: object) -> ModelConfiguration:
    """Return a fresh validated snapshot of one exact current model value."""

    if type(value) is not ModelConfiguration:
        raise ModelConfigurationError("model_configuration must be an exact ModelConfiguration")
    candidate = value
    try:
        return ModelConfiguration(
            input_width=candidate.input_width,
            model_width=candidate.model_width,
            intermediate_width=candidate.intermediate_width,
            block_count=candidate.block_count,
            output_width=candidate.output_width,
            output_bias=candidate.output_bias,
            rms_epsilon=candidate.rms_epsilon,
        )
    except AttributeError as error:
        raise ModelConfigurationError(
            "model_configuration is an incomplete forged exact-type value"
        ) from error


__all__ = ["ModelConfiguration"]
