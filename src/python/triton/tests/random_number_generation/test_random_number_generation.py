"""Behavior tests for the Triton adapter to the shared Python random-number leaf."""

import pytest
from kamerton_canonical import random_number_generation as shared_random

from kamerton_triton.random_number_generation import (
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


class WhenARandomStreamIsConstructed:
    @pytest.mark.parametrize(
        "stream_identifier",
        [
            pytest.param(0x1000_0000_0000_0000, id="parameter_uniform_first"),
            pytest.param(0x1000_0000_11E1_A301, id="parameter_uniform_last"),
            pytest.param(0x1800_0000_0000_0000, id="parameter_normal_first"),
            pytest.param(0x1800_0008_F0D1_80FF, id="parameter_normal_last"),
            pytest.param(0x2000_0000_0000_0000, id="input_zero"),
            pytest.param(0x2000_0000_0000_0003, id="input_three"),
            pytest.param(0x2000_0000_0000_0004, id="input_four"),
            pytest.param(0x2000_0000_0000_0006, id="input_six"),
            pytest.param(0x3000_0000_0000_0000, id="target_zero"),
            pytest.param(0x3000_0000_0000_0001, id="target_one"),
            pytest.param(0x3000_0000_0000_0003, id="target_three"),
            pytest.param(0x3000_0000_0000_0004, id="target_four"),
            pytest.param(0x3000_0000_0000_0006, id="target_six"),
            pytest.param(0x4000_0000_0000_0000, id="explicit_neuron_reset_first"),
            pytest.param(0x4FFF_FFFD_2D8C_BCFF, id="explicit_neuron_reset_last"),
            pytest.param(0x5000_0000_0000_0000, id="case_generation_first"),
            pytest.param(0x5000_0000_0000_0006, id="case_generation_last"),
        ],
    )
    def should_retain_seed_and_identity_when_stream_id_is_assigned(
        self,
        stream_identifier: int,
    ) -> None:
        # Given: one assigned numeric stream identity and a nonzero seed
        seed = 0x0123_4567_89AB_CDEF

        # When: the immutable stream is constructed
        stream = construct_stream(stream_identifier, seed)

        # Then: the exact seed and registered identity are retained
        assert type(stream) is RandomStream
        assert (stream.stream_identifier, stream.key) == (stream_identifier, seed)

    @pytest.mark.parametrize(
        "stream_identifier",
        [
            pytest.param(0, id="outside_domains"),
            pytest.param(0x1000_0000_11E1_A302, id="after_parameter_uniform"),
            pytest.param(0x17FF_FFFF_FFFF_FFFF, id="before_parameter_normal"),
            pytest.param(0x1800_0008_F0D1_8100, id="after_parameter_normal"),
            pytest.param(0x2000_0000_0000_0001, id="unassigned_input_one"),
            pytest.param(0x2000_0000_0000_0002, id="unassigned_input_two"),
            pytest.param(0x2000_0000_0000_0005, id="unassigned_input_five"),
            pytest.param(0x2000_0000_0000_0007, id="unassigned_input_seven"),
            pytest.param(0x3000_0000_0000_0002, id="unassigned_target_two"),
            pytest.param(0x3000_0000_0000_0005, id="unassigned_target_five"),
            pytest.param(0x3000_0000_0000_0007, id="unassigned_target_seven"),
            pytest.param(0x4FFF_FFFD_2D8C_BD00, id="after_explicit_neuron_reset"),
            pytest.param(0x5000_0000_0000_0007, id="after_case_generation"),
        ],
    )
    def should_refuse_when_stream_id_is_unassigned(self, stream_identifier: int) -> None:
        # Given: one numeric identity outside the frozen assigned registry

        # When: stream construction validates the identity before generation
        # Then: construction refuses the unassigned value
        with pytest.raises(ValueError, match="registered stream identity"):
            construct_stream(stream_identifier, 0)


class WhenKnownAnswerCountersArePermuted:
    def should_match_official_words_when_three_random123_vectors_are_used(self) -> None:
        # Given: the three official Random123 Philox4x32-10 counter and key vectors
        # When: each counter is permuted with its supplied key
        # Then: the resulting words exactly match all three official vectors
        assert philox4x32_10(PhiloxBlock(0, 0, 0, 0), 0, 0).as_tuple() == (
            0x6627_E8D5,
            0xE169_C58D,
            0xBC57_AC4C,
            0x9B00_DBD8,
        )
        assert philox4x32_10(
            PhiloxBlock(0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF),
            0xFFFF_FFFF,
            0xFFFF_FFFF,
        ).as_tuple() == (0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD)
        assert philox4x32_10(
            PhiloxBlock(0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344),
            0xA409_3822,
            0x299F_31D0,
        ).as_tuple() == (0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1)


class WhenRandomAccessCrossesCounterBoundaries:
    def should_preserve_absolute_words_when_a_range_crosses_a_block(self) -> None:
        # Given: a stream and an offset at the final lane of one counter block
        stream = construct_stream(0x1000_0000_0000_001D, 17)
        start = WordOffset(0x1_0000_0000, 3)

        # When: three consecutive words are requested across the block boundary
        # Then: the range equals the same absolute words requested independently
        word_offset = start.block_counter * 4 + start.lane
        assert generate_words(stream, word_offset, 3) == (
            stream.word_at(0x1_0000_0000, 3),
            stream.word_at(0x1_0000_0001, 0),
            stream.word_at(0x1_0000_0001, 1),
        )

    def should_match_the_shared_host_leaf_when_a_nonzero_address_is_used(self) -> None:
        # Given: equivalent Triton-facing and shared streams at a nontrivial word offset
        stream_identifier = 0x1000_0000_0000_001D
        seed = 17
        triton_stream = construct_stream(stream_identifier, seed)
        shared_stream = shared_random.construct_stream(stream_identifier, seed)
        start = WordOffset(0x1_0000_0000, 3)
        word_offset = start.block_counter * 4 + start.lane

        # When: both public host routes generate the same crossing range
        triton_words = generate_words(triton_stream, word_offset, 3)
        shared_words = shared_random.generate_words(shared_stream, word_offset, 3)

        # Then: the Triton facade consumes the shared Python-family mechanism exactly
        assert triton_words == shared_words

    def should_refuse_the_range_when_unsigned_66_is_crossed(self) -> None:
        # Given: the greatest address in the canonical unsigned-66 word domain
        maximum = WordOffset.from_canonical_decimal("73786976294838206463")
        assert (maximum.block_counter, maximum.lane) == (0xFFFF_FFFF_FFFF_FFFF, 3)

        # When: a range extends one word beyond that address
        # Then: the stream rejects the overflowing range
        with pytest.raises(ValueError, match="word range is out of range"):
            generate_words(
                construct_stream(0x1000_0000_0000_0000, 0),
                maximum.block_counter * 4 + maximum.lane,
                2,
            )


class WhenWordsAreConvertedToUniformFractions:
    def should_match_full24_bits_when_boundary_words_are_used(self) -> None:
        # Given: words spanning truncation and unit-interval boundary cases
        # When: every word is converted by the full24 route
        # Then: each binary32 result has its exact retained full24 bit pattern
        assert [
            uniform_conversion_bits(word)
            for word in (0x0000_0000, 0x0000_00FF, 0x0000_0100, 0x8000_0000, 0xFFFF_FFFF)
        ] == [0x0000_0000, 0x0000_0000, 0x3380_0000, 0x3F00_0000, 0x3F7F_FFFF]

    def should_delegate_exact_values_when_public_uniform_fraction_is_called(self) -> None:
        # Given: words at zero, midpoint, and the largest unsigned-32 boundary
        words = (0x0000_0000, 0x8000_0000, 0xFFFF_FFFF)

        # When: the exact facade operation and shared family leaf convert every word
        observed = tuple(uniform_fraction(word) for word in words)

        # Then: the Triton facade publishes the unchanged shared values
        assert observed == tuple(shared_random.uniform_fraction(word) for word in words)


class WhenStrictNormalValuesAreSampled:
    def should_consume_the_shared_python_family_leaf_at_an_indexed_address(self) -> None:
        # Given: one strict Triton-facing sampler and the equivalent shared-leaf address
        sampler = StrictNormalSampler()
        shared_math = shared_random.CanonicalNormalMath()

        # When: both routes evaluate the first parameter-matrix coordinate
        observed = sampler.sample_bits(0, 0, 0)
        shared_value = shared_random.normal_conversion(
            key=0,
            random_matrix_ordinal=0,
            element_index=0,
            normal_math=shared_math,
        )

        # Then: the adapter returns the exact shared leaf's protected binary32 payload
        assert observed == shared_random.binary32_bits(shared_value) == 0xBE9E_2D6B


class WhenInitializationScaleArithmeticUsesTheSharedLeaf:
    def should_return_exact_binary32_bits_when_positive_dimensions_are_used(self) -> None:
        # Given: one positive fan-in and two exact binary32 scale payloads
        half_bits = 0x3F00_0000

        # When: inverse-square-root and multiplication route through shared scalar math
        inverse_root = stable_inverse_square_root_bits(4)
        product = multiply_binary32_bits(half_bits, half_bits)

        # Then: both operations retain their exact binary32 results
        assert inverse_root == half_bits
        assert product == 0x3E80_0000

    @pytest.mark.parametrize(
        "value",
        (
            pytest.param(True, id="boolean"),
            pytest.param(0, id="zero"),
            pytest.param(1 << 31, id="after_signed_32"),
        ),
    )
    def should_refuse_when_scale_input_is_not_a_positive_signed_32_integer(
        self,
        value: int,
    ) -> None:
        # Given: one exact value outside the configuration dimension domain

        # When: strict initialization scale arithmetic validates its input
        def derive_scale() -> object:
            return stable_inverse_square_root_bits(value)

        # Then: the shared leaf is not invoked with an unadmitted dimension
        with pytest.raises(ValueError, match="positive signed-32"):
            derive_scale()
