"""The sole reference-RNG doorway for Python initial/reset values and their KATs.

Shared values count once with the reference, never as independent agreement evidence.
Address validation delegates to the reference; this module only preserves refusal labels.
"""

from enum import StrEnum

from kamerton_canonical.data_type.binary32 import (
    multiply_binary32_bits,
    stable_inverse_square_root_bits,
)
from kamerton_canonical.random_number_generation import (
    CanonicalNormalMath,
    NormalSamplerWindowExhaustedError,
    RandomInputError,
    RandomStream,
    binary32_bits,
    construct_stream,
    explicit_neuron_reset_normal_conversion,
    generate_words,
    normal_conversion,
    philox4x32_10,
    uniform_fraction,
)
from kamerton_canonical.random_number_generation import (
    explicit_neuron_reset_address as _reference_reset_address,
)


class ResetAddressErrorCode(StrEnum):
    GENERATION_OUT_OF_RANGE = "generation_out_of_range"
    MATRIX_ORDINAL_OUT_OF_RANGE = "matrix_ordinal_out_of_range"
    BLOCK_COUNTER_OUT_OF_RANGE = "block_counter_out_of_range"
    SAMPLER_ATTEMPT_OUT_OF_RANGE = "sampler_attempt_out_of_range"
    SLICE_OUT_OF_RANGE = "slice_out_of_range"


class ResetAddressError(ValueError):
    """Preserve reset refusal categories without another domain implementation."""

    def __init__(self, code: ResetAddressErrorCode, message: str) -> None:
        self.code = code
        super().__init__(message)


def explicit_neuron_reset_address(
    *,
    neuron_reset_generation: int,
    random_matrix_ordinal: int,
    element_index: int,
    sampler_attempt: int,
) -> tuple[int, int, int, int]:
    """Use the one reference address implementation and preserve refusal labels."""
    try:
        return _reference_reset_address(
            neuron_reset_generation=neuron_reset_generation,
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            sampler_attempt=sampler_attempt,
        )
    except RandomInputError as error:
        role = str(error).split(" ", 1)[0]
        code = {
            "neuron_reset_generation": ResetAddressErrorCode.GENERATION_OUT_OF_RANGE,
            "random_matrix_ordinal": ResetAddressErrorCode.MATRIX_ORDINAL_OUT_OF_RANGE,
            "element_index": ResetAddressErrorCode.BLOCK_COUNTER_OUT_OF_RANGE,
            "sampler_attempt": ResetAddressErrorCode.SAMPLER_ATTEMPT_OUT_OF_RANGE,
        }.get(role)
        if code is None:
            raise
        raise ResetAddressError(code, str(error)) from error


def require_reset_generation(generation: int) -> None:
    """Admit a generation through the reference address, not a second range check."""
    explicit_neuron_reset_address(
        neuron_reset_generation=generation,
        random_matrix_ordinal=1,
        element_index=0,
        sampler_attempt=0,
    )


__all__ = [
    "CanonicalNormalMath",
    "NormalSamplerWindowExhaustedError",
    "RandomInputError",
    "RandomStream",
    "ResetAddressError",
    "ResetAddressErrorCode",
    "binary32_bits",
    "construct_stream",
    "explicit_neuron_reset_address",
    "explicit_neuron_reset_normal_conversion",
    "generate_words",
    "multiply_binary32_bits",
    "normal_conversion",
    "philox4x32_10",
    "require_reset_generation",
    "stable_inverse_square_root_bits",
    "uniform_fraction",
]
