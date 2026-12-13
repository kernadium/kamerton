"""Bounded indexed PRNG-001 normal conversions and their address maps."""

import math
from dataclasses import dataclass
from typing import Final, Protocol, cast, final

from .errors import NormalSamplerWindowExhaustedError, RandomInputError, _require_unsigned
from .philox import Lane
from .stream import _word_at, construct_stream
from .uniform import _round_binary32, uniform_fraction

_U64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_NORMAL_STREAM_BASE: Final = 0x1800_0000_0000_0000
_NORMAL_STREAM_MAXIMUM: Final = 0x1800_0008_F0D1_80FF
_NORMAL_STREAMS_PER_MATRIX: Final = 128
_MAXIMUM_RANDOM_MATRIX_ORDINAL: Final = 300_000_001
_MAXIMUM_NORMAL_ATTEMPTS: Final = 256
_NEURON_RESET_STREAM_BASE: Final = 0x4000_0000_0000_0000
_NEURON_RESET_STREAM_MAXIMUM: Final = 0x4FFF_FFFD_2D8C_BC7F
_NEURON_RESET_RANDOM_MATRIX_ORDINAL_MINIMUM: Final = 1
_NEURON_RESET_RANDOM_MATRIX_ORDINAL_MAXIMUM: Final = 300_000_000
_NEURON_RESET_RANDOM_MATRIX_ORDINAL_RADIX: Final = 300_000_002
_NEURON_RESET_GENERATION_MAXIMUM: Final = 30_023_997
_NEURON_RESET_BLOCK_COUNTER_MAXIMUM: Final = 4_611_686_014_132_420_608


class NormalMath(Protocol):
    """Specify the identified bit functions required by indexed normal conversion."""

    @property
    def identity(self) -> str:
        """Return the provider identity attached to normal-conversion evidence."""

        ...

    def log32(self, value: float) -> float:
        """Return the provider's binary32 logarithm or refuse a non-positive value."""

        ...

    def div32(self, numerator: float, denominator: float) -> float:
        """Return the provider's binary32 quotient or refuse a zero denominator."""

        ...

    def sqrt32(self, value: float) -> float:
        """Return the provider's binary32 square root or refuse a negative value."""

        ...


@final
@dataclass(frozen=True, slots=True)
class DiagnosticNormalMath:
    """Provide host-libm diagnostics without claiming canonical PRNG-001 bit functions."""

    identity: str = "python_3_14_host_libm_binary32_diagnostic_v1"

    def log32(self, value: float) -> float:
        """Return a diagnostic binary32 logarithm or refuse a non-positive value."""

        return _round_binary32(math.log(value))

    def div32(self, numerator: float, denominator: float) -> float:
        """Return a diagnostic binary32 quotient or refuse a zero denominator."""

        return _round_binary32(numerator / denominator)

    def sqrt32(self, value: float) -> float:
        """Return a diagnostic binary32 square root or refuse a negative value."""

        return _round_binary32(math.sqrt(value))


def normal_address(
    *, random_matrix_ordinal: int, element_index: int, sampler_attempt: int
) -> tuple[int, int, Lane, Lane]:
    """Return a PRNG-001 normal address or refuse an invalid coordinate."""

    ordinal = _require_unsigned(
        random_matrix_ordinal, _MAXIMUM_RANDOM_MATRIX_ORDINAL, "random_matrix_ordinal"
    )
    element = _require_unsigned(element_index, _U64_MAXIMUM, "element_index")
    attempt = _require_unsigned(sampler_attempt, _MAXIMUM_NORMAL_ATTEMPTS - 1, "sampler_attempt")
    stream_id = _NORMAL_STREAM_BASE + ordinal * _NORMAL_STREAMS_PER_MATRIX + attempt // 2
    if stream_id > _NORMAL_STREAM_MAXIMUM:
        raise RandomInputError("normal stream mapping is out of range")
    first_lane = 2 * (attempt % 2)
    return stream_id, element, cast(Lane, first_lane), cast(Lane, first_lane + 1)


def explicit_neuron_reset_address(
    *,
    neuron_reset_generation: int,
    random_matrix_ordinal: int,
    element_index: int,
    sampler_attempt: int,
) -> tuple[int, int, Lane, Lane]:
    """Return the exact PRNG-001 address for one reset-weight attempt."""

    generation = _require_unsigned(
        neuron_reset_generation,
        _NEURON_RESET_GENERATION_MAXIMUM,
        "neuron_reset_generation",
    )
    if generation == 0:
        raise RandomInputError("neuron_reset_generation is out of range")
    ordinal = _require_unsigned(
        random_matrix_ordinal,
        _NEURON_RESET_RANDOM_MATRIX_ORDINAL_MAXIMUM,
        "random_matrix_ordinal",
    )
    if ordinal < _NEURON_RESET_RANDOM_MATRIX_ORDINAL_MINIMUM:
        raise RandomInputError("random_matrix_ordinal is not an explicit-neuron-reset matrix")
    element = _require_unsigned(
        element_index,
        _NEURON_RESET_BLOCK_COUNTER_MAXIMUM,
        "element_index",
    )
    attempt = _require_unsigned(
        sampler_attempt,
        _MAXIMUM_NORMAL_ATTEMPTS - 1,
        "sampler_attempt",
    )
    generation_ordinal = (generation - 1) * _NEURON_RESET_RANDOM_MATRIX_ORDINAL_RADIX + ordinal
    stream_id = (
        _NEURON_RESET_STREAM_BASE + generation_ordinal * _NORMAL_STREAMS_PER_MATRIX + attempt // 2
    )
    if stream_id > _NEURON_RESET_STREAM_MAXIMUM:
        raise RandomInputError("explicit neuron reset stream mapping is out of range")
    first_lane = 2 * (attempt % 2)
    return stream_id, element, cast(Lane, first_lane), cast(Lane, first_lane + 1)


def _marsaglia_attempt_at_address(
    checked_key: int,
    address: tuple[int, int, Lane, Lane],
    normal_math: NormalMath,
) -> float | None:
    stream_id, block_counter, first_lane, second_lane = address
    stream = construct_stream(stream_id=stream_id, seed=checked_key)
    first = uniform_fraction(_word_at(stream=stream, block_counter=block_counter, lane=first_lane))
    second = uniform_fraction(
        _word_at(stream=stream, block_counter=block_counter, lane=second_lane)
    )
    first_coordinate = _round_binary32(_round_binary32(2.0 * first) - 1.0)
    second_coordinate = _round_binary32(_round_binary32(2.0 * second) - 1.0)
    first_coordinate_squared = _round_binary32(first_coordinate * first_coordinate)
    second_coordinate_squared = _round_binary32(second_coordinate * second_coordinate)
    radius_squared = _round_binary32(first_coordinate_squared + second_coordinate_squared)
    if not 0.0 < radius_squared < 1.0:
        return None
    log_radius = normal_math.log32(radius_squared)
    numerator = _round_binary32(-2.0 * log_radius)
    quotient = normal_math.div32(numerator, radius_squared)
    multiplier = normal_math.sqrt32(quotient)
    return _round_binary32(first_coordinate * multiplier)


def _marsaglia_attempt(
    checked_key: int,
    random_matrix_ordinal: int,
    element_index: int,
    sampler_attempt: int,
    normal_math: NormalMath,
) -> float | None:
    return _marsaglia_attempt_at_address(
        checked_key,
        normal_address(
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            sampler_attempt=sampler_attempt,
        ),
        normal_math,
    )


def normal_conversion(
    *,
    key: int,
    random_matrix_ordinal: int,
    element_index: int,
    normal_math: NormalMath,
) -> float:
    """Return a PRNG-001 indexed normal or refuse invalid addressing or exhaustion."""

    checked_key = _require_unsigned(key, _U64_MAXIMUM, "key")
    for sampler_attempt in range(_MAXIMUM_NORMAL_ATTEMPTS):
        if (
            accepted := _marsaglia_attempt(
                checked_key,
                random_matrix_ordinal,
                element_index,
                sampler_attempt,
                normal_math,
            )
        ) is not None:
            return accepted
    raise NormalSamplerWindowExhaustedError("normal_sampler_window_exhausted")


def explicit_neuron_reset_normal_conversion(
    *,
    key: int,
    neuron_reset_generation: int,
    random_matrix_ordinal: int,
    element_index: int,
    normal_math: NormalMath,
) -> float:
    """Return one indexed reset normal or refuse outside the finite reset-address domain."""

    checked_key = _require_unsigned(key, _U64_MAXIMUM, "key")
    for sampler_attempt in range(_MAXIMUM_NORMAL_ATTEMPTS):
        address = explicit_neuron_reset_address(
            neuron_reset_generation=neuron_reset_generation,
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            sampler_attempt=sampler_attempt,
        )
        if (
            accepted := _marsaglia_attempt_at_address(checked_key, address, normal_math)
        ) is not None:
            return accepted
    raise NormalSamplerWindowExhaustedError("normal_sampler_window_exhausted")
