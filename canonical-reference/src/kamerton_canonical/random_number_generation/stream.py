"""Registered immutable PRNG-001 streams and checked word-range generation."""

from dataclasses import dataclass
from typing import Final, cast, final

from .errors import RandomInputError, _require_unsigned
from .philox import Lane, _philox_word_at

_U64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_U128_MAXIMUM: Final = (1 << 128) - 1
_WORD_OFFSET_MAXIMUM: Final = (1 << 66) - 1
_PARAMETER_UNIFORM_STREAM_BASE: Final = 0x1000_0000_0000_0000
_PARAMETER_UNIFORM_STREAM_MAXIMUM: Final = _PARAMETER_UNIFORM_STREAM_BASE + 300_000_001
_NORMAL_STREAM_BASE: Final = 0x1800_0000_0000_0000
_NORMAL_STREAM_MAXIMUM: Final = 0x1800_0008_F0D1_80FF
_INPUT_STREAM_BASE: Final = 0x2000_0000_0000_0000
_TARGET_STREAM_BASE: Final = 0x3000_0000_0000_0000
_NEURON_RESET_STREAM_BASE: Final = 0x4000_0000_0000_0000
_NEURON_RESET_STREAM_MAXIMUM: Final = 0x4FFF_FFFD_2D8C_BCFF
_CASE_GENERATION_STREAM_BASE: Final = 0x5000_0000_0000_0000
_REGISTERED_INPUT_STREAMS: Final = frozenset(
    _INPUT_STREAM_BASE + ordinal for ordinal in (0, 3, 4, 6)
)
_REGISTERED_TARGET_STREAMS: Final = frozenset(
    _TARGET_STREAM_BASE + ordinal for ordinal in (0, 1, 3, 4, 6)
)
_REGISTERED_CASE_GENERATION_STREAMS: Final = frozenset(
    _CASE_GENERATION_STREAM_BASE + ordinal for ordinal in range(7)
)
_STREAM_CONSTRUCTION_TOKEN: Final = object()


@final
@dataclass(frozen=True, slots=True, init=False)
class RandomStream:
    """Carry one validated seed and immutable registered numeric stream identity."""

    seed: int
    stream_id: int

    def __init__(
        self,
        *,
        seed: int,
        stream_id: int,
        _construction_token: object | None = None,
    ) -> None:
        if _construction_token is not _STREAM_CONSTRUCTION_TOKEN:
            raise RandomInputError("RandomStream must be created by construct_stream")
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "stream_id", stream_id)


def _is_registered_stream_id(stream_id: int) -> bool:
    return (
        _PARAMETER_UNIFORM_STREAM_BASE <= stream_id <= _PARAMETER_UNIFORM_STREAM_MAXIMUM
        or _NORMAL_STREAM_BASE <= stream_id <= _NORMAL_STREAM_MAXIMUM
        or stream_id in _REGISTERED_INPUT_STREAMS
        or stream_id in _REGISTERED_TARGET_STREAMS
        or _NEURON_RESET_STREAM_BASE <= stream_id <= _NEURON_RESET_STREAM_MAXIMUM
        or stream_id in _REGISTERED_CASE_GENERATION_STREAMS
    )


def construct_stream(stream_id: int, seed: int) -> RandomStream:
    """Return an immutable stream only for an identity assigned by PRNG-001 or SCEN-001."""

    checked_stream_id = _require_unsigned(stream_id, _U64_MAXIMUM, "stream_id")
    checked_seed = _require_unsigned(seed, _U64_MAXIMUM, "seed")
    if not _is_registered_stream_id(checked_stream_id):
        raise RandomInputError("stream_id is not a registered stream identity")
    return RandomStream(
        seed=checked_seed,
        stream_id=checked_stream_id,
        _construction_token=_STREAM_CONSTRUCTION_TOKEN,
    )


def decode_word_offset(word_offset: int) -> tuple[int, Lane]:
    """Return the PRNG-001 counter and lane for a checked 66-bit word offset."""

    block_counter, lane = divmod(
        _require_unsigned(word_offset, _WORD_OFFSET_MAXIMUM, "word_offset"), 4
    )
    return block_counter, cast(Lane, lane)


def _require_word_range(*, word_offset: int, word_count: int) -> tuple[int, int]:
    checked_offset_wide = _require_unsigned(word_offset, _U128_MAXIMUM, "word_offset")
    checked_count = _require_unsigned(word_count, _U128_MAXIMUM, "word_count")
    if checked_offset_wide + checked_count > _U128_MAXIMUM:
        raise RandomInputError("word range addition overflows unsigned 128-bit arithmetic")
    if checked_offset_wide > _WORD_OFFSET_MAXIMUM:
        raise RandomInputError("word_offset is out of range")
    if checked_count and checked_offset_wide + checked_count - 1 > _WORD_OFFSET_MAXIMUM:
        raise RandomInputError("word range is out of range")
    return checked_offset_wide, checked_count


def _require_random_stream(stream: RandomStream) -> RandomStream:
    if type(stream) is not RandomStream:
        raise RandomInputError("stream must be a registered RandomStream")
    return stream


def _word_at(*, stream: RandomStream, block_counter: int, lane: Lane) -> int:
    checked_stream = _require_random_stream(stream)
    return _philox_word_at(
        key=checked_stream.seed,
        stream_id=checked_stream.stream_id,
        block_counter=block_counter,
        lane=lane,
    )


def generate_words(stream: RandomStream, word_offset: int, word_count: int) -> tuple[int, ...]:
    """Return a checked PRNG-001 word range from one registered immutable stream."""

    checked_stream = _require_random_stream(stream)
    checked_offset_wide, checked_count = _require_word_range(
        word_offset=word_offset, word_count=word_count
    )
    generated_words: list[int] = []
    for relative_index in range(checked_count):
        block_counter, lane = decode_word_offset(checked_offset_wide + relative_index)
        generated_words.append(
            _word_at(stream=checked_stream, block_counter=block_counter, lane=lane)
        )
    return tuple(generated_words)
