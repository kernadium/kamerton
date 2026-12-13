"""Given/When/Then coverage for python_jax's shared PRNG-001 host operations."""

from __future__ import annotations

import struct
from typing import cast

import pytest
from kamerton_canonical.random_number_generation import (
    RandomInputError as SharedRandomInputError,
)
from kamerton_canonical.random_number_generation import (
    RandomStream as SharedRandomStream,
)
from kamerton_canonical.random_number_generation import (
    construct_stream as shared_construct_stream,
)
from kamerton_canonical.random_number_generation import (
    generate_words as shared_generate_words,
)
from kamerton_canonical.random_number_generation import (
    philox4x32_10 as shared_philox4x32_10,
)
from kamerton_canonical.random_number_generation import (
    uniform_fraction as shared_uniform_fraction,
)

from kamerton_jax import random_number_generation
from kamerton_jax.random_number_generation import (
    RandomInputError,
    RandomStream,
    construct_stream,
    generate_words,
    uniform_fraction,
)


def _binary32_bits(value: float) -> int:
    return int(struct.unpack("<I", struct.pack("<f", value))[0])


class WhenTheRandomNumberGenerationFacadeIsObserved:
    def should_expose_only_the_shared_operation_when_the_facade_is_imported(self) -> None:
        # Given: the exact backend-free Python-family operation selected by PRNG-001
        expected_names = (
            "RandomInputError",
            "RandomStream",
            "construct_stream",
            "generate_words",
            "uniform_fraction",
        )

        # When: python_jax's public random-number-generation facade is inspected
        observed_names = tuple(random_number_generation.__all__)

        # Then: it aliases the shared leaf and introduces no engine-local implementation
        assert observed_names == expected_names
        assert RandomStream is SharedRandomStream
        assert construct_stream is shared_construct_stream
        assert generate_words is shared_generate_words
        assert uniform_fraction is shared_uniform_fraction
        assert RandomInputError is SharedRandomInputError


class WhenARandomStreamIsConstructed:
    @pytest.mark.parametrize(
        "stream_id",
        (
            pytest.param(0x1000_0000_0000_0000, id="parameter_uniform"),
            pytest.param(0x1800_0008_F0D1_80FF, id="parameter_normal_boundary"),
            pytest.param(0x2000_0000_0000_0006, id="input_data"),
            pytest.param(0x3000_0000_0000_0006, id="target"),
            pytest.param(0x4FFF_FFFD_2D8C_BCFF, id="neuron_reset_boundary"),
            pytest.param(0x5000_0000_0000_0006, id="case_generation"),
        ),
    )
    def should_retain_identity_and_seed_when_a_registered_stream_is_requested(
        self,
        stream_id: int,
    ) -> None:
        # Given: one exact identity assigned by PRNG-001 or SCEN-001 and one maximum seed
        seed = 0xFFFF_FFFF_FFFF_FFFF

        # When: python_jax delegates stream construction to the shared Python-family leaf
        stream = construct_stream(stream_id=stream_id, seed=seed)

        # Then: the exact immutable shared type retains both authenticated values
        assert type(stream) is SharedRandomStream
        assert (stream.stream_id, stream.seed) == (stream_id, seed)

    @pytest.mark.parametrize(
        "stream_id",
        (
            pytest.param(0, id="outside_registered_domains"),
            pytest.param(0x2000_0000_0000_0002, id="unconsumed_input_ordinal"),
            pytest.param(0x4FFF_FFFD_2D8C_BD00, id="unassigned_neuron_reset_tail"),
        ),
    )
    def should_refuse_with_the_shared_type_when_a_stream_identity_is_unregistered(
        self,
        stream_id: int,
    ) -> None:
        # Given: one unsigned numeric identity with no registry assignment

        # When: the python_jax constructor validates the identity through the shared leaf
        with pytest.raises(RandomInputError, match="not a registered stream identity") as captured:
            construct_stream(stream_id=stream_id, seed=0)

        # Then: no raw stream or engine-local refusal is published
        assert type(captured.value) is SharedRandomInputError

    @pytest.mark.parametrize(
        ("stream_id", "seed"),
        (
            pytest.param(True, 0, id="boolean_stream_id"),
            pytest.param(0x1000_0000_0000_0000, True, id="boolean_seed"),
            pytest.param(-1, 0, id="negative_stream_id"),
            pytest.param(0x1000_0000_0000_0000, -1, id="negative_seed"),
            pytest.param(0x1_0000_0000_0000_0000, 0, id="stream_id_above_u64"),
            pytest.param(0x1000_0000_0000_0000, 0x1_0000_0000_0000_0000, id="seed_above_u64"),
        ),
    )
    def should_refuse_with_the_shared_type_when_stream_inputs_are_not_u64(
        self,
        stream_id: object,
        seed: object,
    ) -> None:
        # Given: one stream-construction request outside the closed unsigned-64-bit domain

        # When: the python_jax constructor delegates validation to the shared leaf
        with pytest.raises(RandomInputError) as captured:
            construct_stream(cast(int, stream_id), cast(int, seed))

        # Then: invalid values cannot produce a partially authenticated stream
        assert type(captured.value) is SharedRandomInputError

    def should_refuse_with_the_shared_type_when_random_stream_construction_is_bypassed(
        self,
    ) -> None:
        # Given: valid field values supplied directly to the guarded shared value type

        # When: a caller bypasses the only registered construction operation
        with pytest.raises(RandomInputError, match="created by construct_stream") as captured:
            RandomStream(seed=0, stream_id=0x1000_0000_0000_0000)

        # Then: python_jax exposes no alternate raw stream construction path
        assert type(captured.value) is SharedRandomInputError


class WhenOfficialPhiloxVectorsAreExecuted:
    @pytest.mark.parametrize(
        ("counter", "key", "expected_words"),
        (
            pytest.param(
                (0, 0, 0, 0),
                (0, 0),
                (0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8),
                id="zero_vector",
            ),
            pytest.param(
                (0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFF),
                (0xFFFF_FFFF, 0xFFFF_FFFF),
                (0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD),
                id="all_ones_vector",
            ),
            pytest.param(
                (0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344),
                (0xA409_3822, 0x299F_31D0),
                (0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1),
                id="pi_derived_vector",
            ),
        ),
    )
    def should_match_published_words_when_the_consumed_shared_leaf_is_executed(
        self,
        counter: tuple[int, int, int, int],
        key: tuple[int, int],
        expected_words: tuple[int, int, int, int],
    ) -> None:
        # Given: one official Random123 vector bound by PRNG-001

        # When: the shared implementation linked to python_jax's generate-words alias is executed
        observed_words = shared_philox4x32_10(counter, key)

        # Then: every generated word matches the published permutation exactly
        assert observed_words == expected_words


class WhenRandomWordsAreGenerated:
    def should_publish_fresh_exact_tuples_when_a_registered_range_is_requested_twice(
        self,
    ) -> None:
        # Given: the first registered parameter stream with seed zero
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)

        # When: python_jax requests the same first four words twice through the shared leaf
        first_words = generate_words(stream, word_offset=0, word_count=4)
        second_words = generate_words(stream, word_offset=0, word_count=4)

        # Then: both fresh immutable outputs carry the frozen PRNG-001 prefix
        expected_words = (0x587B_E05D, 0xCCEB_B3D7, 0x5DD6_29EF, 0xBECE_FE79)
        assert first_words == second_words == expected_words
        assert type(first_words) is tuple
        assert first_words is not second_words

    def should_match_boundary_words_when_a_range_ends_at_the_final_address(self) -> None:
        # Given: one registered stream and a two-word range ending at unsigned-66 maximum
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
        word_count = 2

        # When: python_jax generates exactly the remaining legal words
        observed_words = generate_words(
            stream,
            word_offset=(1 << 66) - word_count,
            word_count=word_count,
        )

        # Then: both words match the frozen boundary KAT
        assert observed_words == (0x41A3_3495, 0x3CA5_C064)

    @pytest.mark.parametrize(
        ("word_offset", "word_count", "message"),
        (
            pytest.param(True, 0, "unsigned integer", id="boolean_word_offset"),
            pytest.param(0, True, "unsigned integer", id="boolean_word_count"),
            pytest.param(-1, 0, "word_offset is out of range", id="negative_word_offset"),
            pytest.param(0, -1, "word_count is out of range", id="negative_word_count"),
            pytest.param(1 << 66, 0, "word_offset is out of range", id="offset_above_u66"),
            pytest.param(
                (1 << 66) - 1,
                2,
                "word range is out of range",
                id="range_above_u66",
            ),
            pytest.param(
                (1 << 128) - 1,
                1,
                "addition overflows unsigned 128-bit arithmetic",
                id="range_addition_overflow",
            ),
        ),
    )
    def should_refuse_with_the_shared_type_when_a_word_range_is_invalid(
        self,
        word_offset: object,
        word_count: object,
        message: str,
    ) -> None:
        # Given: one registered stream and a range outside the checked address contract
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)

        # When: python_jax validates the complete range before generating destination words
        with pytest.raises(RandomInputError, match=message) as captured:
            generate_words(
                stream,
                word_offset=cast(int, word_offset),
                word_count=cast(int, word_count),
            )

        # Then: no partial tuple or engine-local refusal is published
        assert type(captured.value) is SharedRandomInputError

    def should_refuse_with_the_shared_type_when_stream_authentication_is_missing(self) -> None:
        # Given: an arbitrary object substituted for an authenticated shared RandomStream
        untrusted_stream = cast(RandomStream, object())

        # When: python_jax validates stream authority before generating destination words
        with pytest.raises(RandomInputError, match="registered RandomStream") as captured:
            generate_words(untrusted_stream, word_offset=0, word_count=1)

        # Then: no random word or engine-local refusal is published
        assert type(captured.value) is SharedRandomInputError


class WhenAWordIsConvertedToAUniformFraction:
    @pytest.mark.parametrize(
        ("word", "expected_bits"),
        (
            pytest.param(0x0000_0000, 0x0000_0000, id="zero"),
            pytest.param(0x0000_00FF, 0x0000_0000, id="low_byte_truncation"),
            pytest.param(0x0000_0100, 0x3380_0000, id="least_positive_step"),
            pytest.param(0x8000_0000, 0x3F00_0000, id="half"),
            pytest.param(0xFFFF_FFFF, 0x3F7F_FFFF, id="maximum"),
        ),
    )
    def should_match_frozen_binary32_bits_when_a_u32_word_is_supplied(
        self,
        word: int,
        expected_bits: int,
    ) -> None:
        # Given: one admitted unsigned word and its frozen full24 binary32 result

        # When: the python_jax facade consumes the shared Python-family conversion leaf
        observed_bits = _binary32_bits(uniform_fraction(word))

        # Then: its public result is bit-exact without JAX or device participation
        assert observed_bits == expected_bits

    @pytest.mark.parametrize(
        "word",
        (
            pytest.param(True, id="boolean"),
            pytest.param(1.0, id="non_integer"),
            pytest.param(-1, id="below_u32"),
            pytest.param(0x1_0000_0000, id="above_u32"),
        ),
    )
    def should_refuse_with_the_shared_type_when_a_word_is_not_u32(self, word: object) -> None:
        # Given: one value outside the closed unsigned-32-bit input domain

        # When: the python_jax facade validates the word through the shared leaf
        with pytest.raises(RandomInputError) as captured:
            uniform_fraction(cast(int, word))

        # Then: no alternate conversion or engine-local refusal type was introduced
        assert type(captured.value) is SharedRandomInputError
