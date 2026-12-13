"""Refusals and typed addressing of the Triton Philox host adapter."""

from __future__ import annotations

from typing import cast

import pytest
from kamerton_canonical import random_number_generation as shared_random

from kamerton_triton.random_number_generation import (
    PhiloxBlock,
    RandomStream,
    WordOffset,
    construct_stream,
    generate_words,
    multiply_binary32_bits,
    philox4x32_10,
)

_STREAM_IDENTIFIER = 0x1000_0000_0000_001D
_SEED = 17
_ORDERED_WORDS = (0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344)
_FULLWIDTH_ONE = chr(0xFF11)


class WhenABlockWordIsSelectedByLane:
    @pytest.mark.parametrize(
        ("lane", "expected"),
        (
            pytest.param(0, 0x243F_6A88, id="first-lane"),
            pytest.param(3, 0x0370_7344, id="last-lane"),
        ),
    )
    def should_return_the_word_at_exactly_that_position(self, lane: int, expected: int) -> None:
        # Given: one block of four distinct explicitly ordered words
        block = PhiloxBlock(*_ORDERED_WORDS)

        # When: one in-range lane is selected
        word = block.word(lane)

        # Then: the word stored at that lane is returned unchanged
        assert word == expected

    @pytest.mark.parametrize(
        "lane",
        (
            pytest.param(4, id="one-past-last-lane"),
            pytest.param(-1, id="negative-lane"),
            pytest.param(True, id="boolean-lane"),
        ),
    )
    def should_refuse_a_lane_outside_the_block(self, lane: int) -> None:
        # Given: one valid block of four words
        block = PhiloxBlock(*_ORDERED_WORDS)

        # When: a lane outside the four exact integer positions is selected
        with pytest.raises(ValueError, match="lane") as error:
            block.word(lane)

        # Then: the adapter refuses with its exact lane-domain message
        assert str(error.value) == "Philox lane must be in [0, 4)"


class WhenPhiloxOperandsLeaveTheirUnsignedDomains:
    @pytest.mark.parametrize(
        ("words", "message"),
        (
            pytest.param(
                (1 << 32, 0, 0, 0),
                "word_zero must be an unsigned 32-bit integer",
                id="first-word-overflows",
            ),
            pytest.param(
                (0, 0, 0, -1),
                "word_three must be an unsigned 32-bit integer",
                id="last-word-negative",
            ),
        ),
    )
    def should_refuse_a_counter_word_outside_unsigned_32(
        self,
        words: tuple[int, int, int, int],
        message: str,
    ) -> None:
        # Given: four counter words with exactly one adjacent out-of-range value
        # When: the block is constructed
        with pytest.raises(ValueError, match="unsigned") as error:
            PhiloxBlock(*words)

        # Then: the refusal names the offending word role and width
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("key_low", "key_high", "message"),
        (
            pytest.param(1 << 32, 0, "key_low must be an unsigned 32-bit integer", id="key-low"),
            pytest.param(0, -1, "key_high must be an unsigned 32-bit integer", id="key-high"),
        ),
    )
    def should_refuse_a_key_half_outside_unsigned_32(
        self,
        key_low: int,
        key_high: int,
        message: str,
    ) -> None:
        # Given: a valid zero counter and one key half just outside its domain
        counter = PhiloxBlock(0, 0, 0, 0)

        # When: the permutation is requested
        with pytest.raises(ValueError, match="unsigned") as error:
            philox4x32_10(counter, key_low, key_high)

        # Then: the key is refused before the shared permutation runs
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("block_counter", "lane", "message"),
        (
            pytest.param(
                1 << 64, 0, "block_counter must be an unsigned 64-bit integer", id="counter"
            ),
            pytest.param(0, 4, "lane must be an unsigned 2-bit integer", id="lane"),
        ),
    )
    def should_refuse_a_word_address_outside_its_widths(
        self,
        block_counter: int,
        lane: int,
        message: str,
    ) -> None:
        # Given: a block counter and lane with exactly one component out of range
        # When: the typed word address is constructed
        with pytest.raises(ValueError, match="unsigned") as error:
            WordOffset(block_counter, lane)

        # Then: the offending address component is named with its bit width
        assert str(error.value) == message

    @pytest.mark.parametrize(
        ("left_bits", "right_bits", "message"),
        (
            pytest.param(1 << 32, 0, "left_bits must be an unsigned 32-bit integer", id="left"),
            pytest.param(0, -1, "right_bits must be an unsigned 32-bit integer", id="right"),
        ),
    )
    def should_refuse_a_binary32_payload_outside_unsigned_32(
        self,
        left_bits: int,
        right_bits: int,
        message: str,
    ) -> None:
        # Given: one binary32 payload operand just outside the 32-bit domain
        # When: exact binary32 multiplication is requested
        with pytest.raises(ValueError, match="unsigned") as error:
            multiply_binary32_bits(left_bits, right_bits)

        # Then: the operand is refused before the shared rounding leaf runs
        assert str(error.value) == message


class WhenAWordOffsetIsParsedFromCanonicalDecimal:
    @pytest.mark.parametrize(
        "spelling",
        (
            pytest.param("", id="empty"),
            pytest.param("01", id="leading-zero"),
            pytest.param(_FULLWIDTH_ONE, id="fullwidth-digit"),
            pytest.param("12a", id="trailing-letter"),
            pytest.param("-1", id="negative-sign"),
            pytest.param("+1", id="positive-sign"),
            pytest.param(" 1", id="leading-space"),
        ),
    )
    def should_refuse_a_noncanonical_unsigned_decimal(self, spelling: str) -> None:
        # Given: one spelling adjacent to a canonical unsigned decimal
        # When: the word offset is parsed
        with pytest.raises(ValueError, match="canonical") as error:
            WordOffset.from_canonical_decimal(spelling)

        # Then: the spelling itself is refused before any integer conversion is trusted
        assert str(error.value) == "word_offset must be canonical unsigned decimal"

    def should_refuse_the_first_address_beyond_unsigned_66(self) -> None:
        # Given: the canonical decimal spelling of exactly 2^66
        spelling = str(1 << 66)

        # When: the word offset is parsed
        with pytest.raises(ValueError, match="word_offset") as error:
            WordOffset.from_canonical_decimal(spelling)

        # Then: the address is refused as outside the unsigned-66 word domain
        assert str(error.value) == "word_offset must be in [0, 2^66)"


class WhenAStreamWordIsReadAtATypedOffset:
    def should_equal_the_shared_leaf_word_at_the_same_absolute_address(self) -> None:
        # Given: a Triton stream, its shared-leaf twin, and the last lane of a high block
        stream = construct_stream(_STREAM_IDENTIFIER, _SEED)
        shared_stream = shared_random.construct_stream(_STREAM_IDENTIFIER, _SEED)
        offset = WordOffset(0x1_0000_0000, 3)

        # When: the word is read through the typed offset
        word = stream.word_at_offset(offset)

        # Then: it is the shared leaf's word at absolute address block * 4 + lane
        assert word == shared_random.generate_words(shared_stream, 0x4_0000_0003, 1)[0]


class WhenGenerateWordsReceivesAForeignStream:
    def should_refuse_a_stream_that_was_not_constructed_by_the_adapter(self) -> None:
        # Given: a genuine stream of the shared leaf rather than the Triton adapter
        foreign = shared_random.construct_stream(_STREAM_IDENTIFIER, _SEED)

        # When: the adapter is asked to generate words from it
        with pytest.raises(ValueError, match="construct_stream") as error:
            generate_words(cast(RandomStream, foreign), 0, 1)

        # Then: the adapter refuses instead of reading another layer's stream
        assert str(error.value) == "stream must come from construct_stream"
