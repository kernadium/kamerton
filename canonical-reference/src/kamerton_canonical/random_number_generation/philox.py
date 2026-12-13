"""Exact PRNG-001 Philox4x32-10 permutation and internal word addressing."""

from typing import Final, Literal, cast

from .errors import _require_unsigned

_WORD_MASK: Final = 0xFFFF_FFFF
_U64_MAXIMUM: Final = 0xFFFF_FFFF_FFFF_FFFF
_MULTIPLIER_ZERO: Final = 0xD251_1F53
_MULTIPLIER_ONE: Final = 0xCD9E_8D57
_KEY_INCREMENT_ZERO: Final = 0x9E37_79B9
_KEY_INCREMENT_ONE: Final = 0xBB67_AE85
_ROUND_COUNT: Final = 10

type Lane = Literal[0, 1, 2, 3]


def _multiply_high_low(left: int, right: int) -> tuple[int, int]:
    product = left * right
    return (product >> 32) & _WORD_MASK, product & _WORD_MASK


def philox4x32_10(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Return the exact ten-round Philox4x32 permutation or refuse an invalid word."""

    checked_counter = tuple(_require_unsigned(word, _WORD_MASK, "counter word") for word in counter)
    checked_key = tuple(_require_unsigned(word, _WORD_MASK, "key word") for word in key)
    counter_zero, counter_one, counter_two, counter_three = checked_counter
    key_zero, key_one = checked_key
    for round_number in range(_ROUND_COUNT):
        product_zero_high, product_zero_low = _multiply_high_low(_MULTIPLIER_ZERO, counter_zero)
        product_one_high, product_one_low = _multiply_high_low(_MULTIPLIER_ONE, counter_two)
        counter_zero, counter_one, counter_two, counter_three = (
            (product_one_high ^ counter_one ^ key_zero) & _WORD_MASK,
            product_one_low,
            (product_zero_high ^ counter_three ^ key_one) & _WORD_MASK,
            product_zero_low,
        )
        if round_number + 1 < _ROUND_COUNT:
            key_zero = (key_zero + _KEY_INCREMENT_ZERO) & _WORD_MASK
            key_one = (key_one + _KEY_INCREMENT_ONE) & _WORD_MASK
    return counter_zero, counter_one, counter_two, counter_three


def _philox_word_at(*, key: int, stream_id: int, block_counter: int, lane: Lane) -> int:
    """Return one word for an already registered stream identity."""

    checked_key = _require_unsigned(key, _U64_MAXIMUM, "key")
    checked_stream = _require_unsigned(stream_id, _U64_MAXIMUM, "stream_id")
    checked_counter = _require_unsigned(block_counter, _U64_MAXIMUM, "block_counter")
    checked_lane = _require_unsigned(lane, 3, "lane")
    counter_words = (
        checked_counter & _WORD_MASK,
        (checked_counter >> 32) & _WORD_MASK,
        checked_stream & _WORD_MASK,
        (checked_stream >> 32) & _WORD_MASK,
    )
    key_words = (checked_key & _WORD_MASK, (checked_key >> 32) & _WORD_MASK)
    return philox4x32_10(counter_words, key_words)[cast(Lane, checked_lane)]
