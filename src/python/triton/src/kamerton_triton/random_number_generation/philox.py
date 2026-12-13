"""Triton host adapter over the shared Python-family determinism leaf."""

from __future__ import annotations

from dataclasses import dataclass, field

from kamerton_python_shared import random_number_generation as _shared_binary32
from kamerton_python_shared import random_number_generation as _shared_random

_WORD_OFFSET_MAXIMUM = (1 << 66) - 1
_WORDS_PER_BLOCK = 4
_MAXIMUM_SIGNED_32 = (1 << 31) - 1


def _require_unsigned(value: int, bit_count: int, role: str) -> int:
    if type(value) is not int or not 0 <= value < 1 << bit_count:
        raise ValueError(f"{role} must be an unsigned {bit_count}-bit integer")
    return value


@dataclass(frozen=True, slots=True)
class PhiloxBlock:
    """Four explicitly ordered unsigned 32-bit words."""

    word_zero: int
    word_one: int
    word_two: int
    word_three: int

    def __post_init__(self) -> None:
        for role, value in zip(
            ("word_zero", "word_one", "word_two", "word_three"),
            self.as_tuple(),
            strict=True,
        ):
            _require_unsigned(value, 32, role)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.word_zero, self.word_one, self.word_two, self.word_three

    def word(self, lane: int) -> int:
        if type(lane) is not int or not 0 <= lane < _WORDS_PER_BLOCK:
            raise ValueError("Philox lane must be in [0, 4)")
        return self.as_tuple()[lane]


@dataclass(frozen=True, slots=True)
class WordOffset:
    """One checked unsigned-66 word address split into block and lane."""

    block_counter: int
    lane: int

    def __post_init__(self) -> None:
        _require_unsigned(self.block_counter, 64, "block_counter")
        _require_unsigned(self.lane, 2, "lane")

    @classmethod
    def from_canonical_decimal(cls, value: str) -> WordOffset:
        if not value or (len(value) > 1 and value[0] == "0") or not value.isascii():
            raise ValueError("word_offset must be canonical unsigned decimal")
        if any(character < "0" or character > "9" for character in value):
            raise ValueError("word_offset must be canonical unsigned decimal")
        integer = int(value)
        if integer > _WORD_OFFSET_MAXIMUM:
            raise ValueError("word_offset must be in [0, 2^66)")
        block_counter, lane = divmod(integer, _WORDS_PER_BLOCK)
        return cls(block_counter, lane)


def philox4x32_10(counter: PhiloxBlock, key_low: int, key_high: int) -> PhiloxBlock:
    """Apply the shared host Philox permutation through the Triton facade."""

    _require_unsigned(key_low, 32, "key_low")
    _require_unsigned(key_high, 32, "key_high")
    words = _shared_random.philox4x32_10(counter.as_tuple(), (key_low, key_high))
    return PhiloxBlock(*words)


@dataclass(frozen=True, slots=True)
class RandomStream:
    """Triton-facing view of one shared, validated host random stream."""

    key: int
    stream_identifier: int
    _shared_stream: _shared_random.RandomStream = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_shared_stream",
            _shared_random.construct_stream(self.stream_identifier, self.key),
        )

    def word_at(self, block_counter: int, lane: int) -> int:
        _require_unsigned(block_counter, 64, "block_counter")
        _require_unsigned(lane, 2, "lane")
        word_offset = block_counter * _WORDS_PER_BLOCK + lane
        return _shared_random.generate_words(self._shared_stream, word_offset, 1)[0]

    def word_at_offset(self, offset: WordOffset) -> int:
        return self.word_at(offset.block_counter, offset.lane)


def construct_stream(stream_id: int, seed: int) -> RandomStream:
    """Construct an immutable stream only for a frozen registered identity."""

    return RandomStream(seed, stream_id)


def generate_words(
    stream: RandomStream,
    word_offset: int,
    word_count: int,
) -> tuple[int, ...]:
    """Generate the requested absolute word range through the shared family leaf."""

    if type(stream) is not RandomStream:
        raise ValueError("stream must come from construct_stream")
    return _shared_random.generate_words(stream._shared_stream, word_offset, word_count)


def uniform_fraction(word: int) -> float:
    """Apply the shared PRNG-001 full24 conversion into [0, 1)."""

    return _shared_random.uniform_fraction(word)


def uniform_conversion_bits(word: int) -> int:
    """Return the exact binary32 representation used by conformance KATs."""

    return _shared_random.binary32_bits(uniform_fraction(word))


@dataclass(frozen=True, slots=True)
class StrictNormalSampler:
    """Triton-facing owner of one shared Python-family strict normal sampler."""

    _normal_math: _shared_random.CanonicalNormalMath = field(
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "_normal_math", _shared_random.CanonicalNormalMath())

    def sample_bits(
        self,
        key: int,
        random_matrix_ordinal: int,
        element_index: int,
    ) -> int:
        """Return one indexed normal as its exact shared-leaf binary32 payload."""

        value = _shared_random.normal_conversion(
            key=key,
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            normal_math=self._normal_math,
        )
        return _shared_random.binary32_bits(value)


def stable_inverse_square_root_bits(value: int) -> int:
    """Delegate strict initialization scale arithmetic to the shared family leaf."""

    if type(value) is not int or not 1 <= value <= _MAXIMUM_SIGNED_32:
        raise ValueError("initialization scale input must be a positive signed-32 integer")
    return _shared_binary32.stable_inverse_square_root_bits(value)


def multiply_binary32_bits(left_bits: int, right_bits: int) -> int:
    """Multiply two binary32 payloads through the shared exact-rounding leaf."""

    _require_unsigned(left_bits, 32, "left_bits")
    _require_unsigned(right_bits, 32, "right_bits")
    return _shared_binary32.multiply_binary32_bits(left_bits, right_bits)
