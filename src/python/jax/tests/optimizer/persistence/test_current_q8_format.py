"""Execute selected OPT-STATE-001 table and persisted-format KATs through actual JAX programs."""

import hashlib
import struct

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from kamerton_python_test_support.q8_hard_cases import (
    Q8DecodeCase,
    Q8EncodeCase,
    assert_canonical_decoding,
    assert_canonical_encoding,
    parametrize_hard_q8_decodes,
    parametrize_hard_q8_encodes,
)

from kamerton_jax.optimizer.device_program import programs, reset_programs
from kamerton_jax.optimizer.device_program.codebook_data import (
    SIGNED_CODEBOOK_SHA256,
    SIGNED_CODEBOOK_WORDS,
    UNSIGNED_CODEBOOK_SHA256,
    UNSIGNED_CODEBOOK_WORDS,
)


class WhenSelectedQ8FormatRunsOnJax:
    @pytest.mark.parametrize(
        ("signed", "words", "expected"),
        (
            pytest.param(True, SIGNED_CODEBOOK_WORDS, SIGNED_CODEBOOK_SHA256, id="signed"),
            pytest.param(False, UNSIGNED_CODEBOOK_WORDS, UNSIGNED_CODEBOOK_SHA256, id="unsigned"),
        ),
    )
    def should_match_every_retained_word_when_the_device_lookup_is_compiled(
        self, signed: bool, words: tuple[int, ...], expected: str
    ) -> None:
        # Given: all 256 exact bytes bound by the selected OPT-STATE-001 table identity
        payload = struct.pack("<256I", *words)
        assert hashlib.sha256(payload).hexdigest() == expected

        # When: the production compiled gather runs across every code
        lookup = jax.jit(lambda codes: programs._codebook_value(codes, signed=signed))
        values = np.asarray(lookup(jnp.arange(256, dtype=jnp.int32)))

        # Then: no approximate reconstruction changes any retained table word
        assert values.astype("<f4").tobytes() == payload

    @pytest.mark.parametrize(
        ("signed", "values", "codes", "decoded_words"),
        (
            pytest.param(
                True,
                (-1.0, -0.5, -0.1, -0.01, -0.0001, -0.0, 0.0, 0.0001, 0.01, 0.1, 0.5, 1.0),
                (0, 35, 64, 96, 120, 127, 127, 134, 158, 190, 219, 255),
                (
                    0xBF7E3333,
                    0xBF003333,
                    0xBDC9EB85,
                    0xBC1F3B64,
                    0xB8BA1F4B,
                    0,
                    0,
                    0x38BA1F4B,
                    0x3C1F3B64,
                    0x3DC9EB85,
                    0x3F003333,
                    0x3F800000,
                ),
                id="signed-scale-one",
            ),
            pytest.param(
                False,
                (0.0, 1.0e-8, 1.0e-6, 1.0e-4, 0.01, 0.1, 0.5, 1.0),
                (0, 0, 2, 14, 62, 126, 183, 255),
                (
                    0x336C3924,
                    0x336C3924,
                    0x35500998,
                    0x38C5EB31,
                    0x3C218937,
                    0x3DCB5C29,
                    0x3EFE9999,
                    0x3F800000,
                ),
                id="unsigned-scale-one",
            ),
        ),
    )
    def should_match_existing_codes_and_decode_words_when_scale_one_kats_run(
        self,
        signed: bool,
        values: tuple[float, ...],
        codes: tuple[int, ...],
        decoded_words: tuple[int, ...],
    ) -> None:
        # Given: the unchanged scale-one KAT values/codes from canonical test_optimizer_codec
        source = jnp.asarray(values, dtype=jnp.float32)

        # When: actual production encode and persisted decode execute on JAX CPU
        encoded, scale = programs._encode_q8(source, signed=signed)
        decoded = programs._decode_q8(encoded, scale, signed=signed)
        repeated, repeated_scale = programs._encode_q8(decoded, signed=signed)

        # Then: selected codes/words and a resumed encode/decode roundtrip remain exact
        assert tuple(np.asarray(encoded)) == codes
        assert tuple(np.asarray(decoded).view(np.uint32)) == decoded_words
        assert np.asarray(scale).view(np.uint32).tolist() == [0x3F800000]
        assert np.array_equal(np.asarray(repeated), np.asarray(encoded))
        assert np.array_equal(np.asarray(repeated_scale), np.asarray(scale))

    @pytest.mark.parametrize(
        ("signed", "midpoint_word", "lower_code"),
        (
            pytest.param(True, 0x3F059999, 220, id="signed"),
            pytest.param(False, 0x3DF80000, 129, id="unsigned"),
        ),
    )
    def should_choose_lower_code_in_both_programs_when_existing_exact_midpoint_is_encoded(
        self, signed: bool, midpoint_word: int, lower_code: int
    ) -> None:
        # Given: the retained exact fp32 midpoint KAT and the selected device table
        midpoint = np.asarray([midpoint_word], dtype=np.uint32).view(np.float32)[0]
        values = jnp.asarray([midpoint, 1.0], dtype=jnp.float32)
        table = programs._codebook_value(jnp.arange(256, dtype=jnp.int32), signed=signed)

        # When: ordinary update and neuron reset each encode the same fixed-scale block
        ordinary, _ = programs._encode_q8(values, signed=signed)
        reset_codes, _ = reset_programs._encode_block(values, table, signed=signed)

        # Then: both optimizer programs obey the lower numeric byte tie law
        assert int(ordinary[0]) == int(reset_codes[0]) == lower_code

    def should_use_single_zero_code_when_both_zero_signs_form_a_zero_block(self) -> None:
        # Given: one final partial block containing both binary32 zero signs
        values = jnp.asarray([0.0, -0.0], dtype=jnp.float32)
        table = programs._codebook_value(jnp.arange(256, dtype=jnp.int32), signed=True)

        # When: ordinary update and neuron reset materialize zero-block storage
        ordinary, scale = programs._encode_q8(values, signed=True)
        reset_codes, reset_scale = reset_programs._encode_block(values, table, signed=True)

        # Then: selected signed zero127 and positive scale zero are exact in both paths
        assert np.asarray(ordinary).tolist() == np.asarray(reset_codes).tolist() == [127, 127]
        assert np.asarray(scale).view(np.uint32).tolist() == [0]
        assert int(np.asarray(reset_scale).view(np.uint32)) == 0

    @pytest.mark.parametrize(
        ("code", "invalid"),
        (
            pytest.param(127, False, id="selected-single-zero"),
            pytest.param(128, True, id="obsolete-second-zero"),
        ),
    )
    def should_validate_resumed_zero_blocks_when_update_and_reset_consume_persisted_codes(
        self, code: int, invalid: bool
    ) -> None:
        # Given: a zero-scale retained state with either the selected or obsolete signed code
        first_code = jnp.full((2, 2), code, dtype=jnp.uint8)
        second_code = jnp.zeros((2, 2), dtype=jnp.uint8)
        scale = jnp.zeros((1,), dtype=jnp.float32)
        first = programs._decode_q8(first_code, scale, signed=True)
        second = programs._decode_q8(second_code, scale, signed=False)
        codes = jnp.arange(256, dtype=jnp.int32)
        signed = programs._codebook_value(codes, signed=True)
        unsigned = programs._codebook_value(codes, signed=False)

        # When: update status and an actual compiled neuron reset consume the retained image
        update_invalid = programs._q8_input_status(
            (first_code, scale, first), (second_code, scale, second)
        )
        reset = jax.jit(
            reset_programs.reset_blockwise_q8_moments_row,
            static_argnames=("fixed_indices", "touched_blocks"),
        )
        result = reset(
            (first_code, scale, second_code, scale, signed, unsigned),
            fixed_indices=(0,),
            touched_blocks=(0,),
        )

        # Then: selected source succeeds, old source refuses, and the original input is unchanged
        assert bool(np.asarray(update_invalid)) is invalid
        assert bool(np.asarray(result[-1])) is invalid
        assert np.asarray(first_code).tolist() == [[code, code], [code, code]]
        if not invalid:
            assert np.asarray(result[0]).tolist() == [[127, 127], [127, 127]]


def _assert_both_programs_encode_canonically(case: Q8EncodeCase, device: jax.Device | None) -> None:
    signed = case.signed
    exact = programs.flushes_subnormal_floats((device or jax.devices()[0]).platform)
    with jax.enable_x64():
        table = programs._codebook_value(jnp.arange(256, dtype=jnp.int32), signed=signed)
        placed = jax.device_put(case.values(), device)
        ordinary_codes, ordinary_scale = jax.jit(
            lambda block: programs._encode_q8(block, signed=signed, exact_float32=exact)
        )(placed)
        reset_codes, reset_scale = jax.jit(
            lambda block, codebook: reset_programs._encode_block(block, codebook, signed=signed)
        )(placed, jax.device_put(table, device))
    assert_canonical_encoding(case, ordinary_codes, ordinary_scale)
    assert_canonical_encoding(case, reset_codes, reset_scale)


def _assert_both_programs_decode_canonically(case: Q8DecodeCase, device: jax.Device | None) -> None:
    signed = case.signed
    exact = programs.flushes_subnormal_floats((device or jax.devices()[0]).platform)
    with jax.enable_x64():
        table = programs._codebook_value(jnp.arange(256, dtype=jnp.int32), signed=signed)
        placed_codes = jax.device_put(case.codes(), device)
        placed_scale = jax.device_put(case.scale(), device)
        ordinary = jax.jit(
            lambda code, factor: programs._decode_q8(
                code, factor, signed=signed, exact_float32=exact
            )
        )(placed_codes, placed_scale)
        reset = jax.jit(reset_programs._decode_q8)(
            placed_codes, placed_scale, jax.device_put(table, device)
        )
    assert_canonical_decoding(case, ordinary)
    assert_canonical_decoding(case, reset)


class WhenTheHardQ8CasesRunOnTheHostRoute:
    @parametrize_hard_q8_encodes
    def should_store_the_canonical_codes_and_scale_when_a_hard_block_is_encoded(
        self, case: Q8EncodeCase
    ) -> None:
        # Given: one hard block, with subnormal values or values next to a code midpoint
        # When: the ordinary update and the neuron reset programs encode it on the CPU
        # Then: codes and scale equal the canonical codec's, although the runtime flushes subnormals
        _assert_both_programs_encode_canonically(case, device=None)

    @parametrize_hard_q8_decodes
    def should_return_the_canonical_words_when_every_code_is_decoded_with_a_hard_scale(
        self, case: Q8DecodeCase
    ) -> None:
        # Given: every code of one codebook and a normal scale whose products include subnormals
        # When: both programs decode them on the CPU
        # Then: each product keeps its exact float32 word, the subnormal ones included
        _assert_both_programs_decode_canonically(case, device=None)


@pytest.mark.rocm
class WhenTheHardQ8CasesRunOnTheDeviceRoute:
    @parametrize_hard_q8_encodes
    def should_store_the_canonical_codes_and_scale_when_a_hard_block_is_encoded(
        self, case: Q8EncodeCase
    ) -> None:
        # Given: the same hard block
        # When: both programs encode it on the GPU
        # Then: codes and scale equal the canonical codec's
        _assert_both_programs_encode_canonically(case, device=jax.devices("gpu")[0])

    @parametrize_hard_q8_decodes
    def should_return_the_canonical_words_when_every_code_is_decoded_with_a_hard_scale(
        self, case: Q8DecodeCase
    ) -> None:
        # Given: every code of one codebook and a normal scale whose products include subnormals
        # When: both programs decode them on the GPU
        # Then: each product keeps its exact float32 word
        _assert_both_programs_decode_canonically(case, device=jax.devices("gpu")[0])
