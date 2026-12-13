from unittest.mock import Mock

import numpy as np
import pytest

import kamerton_canonical.random_number_generation.normal as normal_module
from kamerton_canonical.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_canonical.engine import (
    BackwardRequest,
    CachedForwardRequest,
    backward,
    forward,
    initialize_parameters,
    parameter_specs,
    random_matrix_ordinal,
)
from kamerton_canonical.random_number_generation import (
    DiagnosticNormalMath,
    NormalSamplerWindowExhaustedError,
    RandomInputError,
    binary32_bits,
    construct_stream,
    decode_word_offset,
    generate_words,
    normal_address,
    normal_conversion,
    philox4x32_10,
    uniform_fraction,
)
from tests.configuration.configuration_authority_support import authenticated_initialization_input

_MAXIMUM_NORMAL_ATTEMPTS = 256


class WhenPhiloxReceivesAnOfficialVector:
    @pytest.mark.parametrize(
        ("counter", "key", "expected"),
        (
            (
                (0, 0, 0, 0),
                (0, 0),
                (0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8),
            ),
            (
                (0xFFFF_FFFF,) * 4,
                (0xFFFF_FFFF,) * 2,
                (0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD),
            ),
            (
                (0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344),
                (0xA409_3822, 0x299F_31D0),
                (0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1),
            ),
        ),
        ids=("zero-vector", "all-ones-vector", "pi-derived-vector"),
    )
    def should_match_the_published_output_words(
        self,
        counter: tuple[int, int, int, int],
        key: tuple[int, int],
        expected: tuple[int, int, int, int],
    ) -> None:
        # Given: the table supplies a published Philox counter, key, and output vector

        # When: ten Philox rounds transform the supplied counter
        observed = philox4x32_10(counter, key)

        # Then: every output word matches the published vector
        assert observed == expected


class WhenAWordIsReadByRandomAccess:
    def should_map_the_key_stream_counter_and_each_lane(self) -> None:
        # Given: a fixed key, stream, and counter identify one four-word block
        seed = 0x0123_4567_89AB_CDEF
        stream_id = 0x1000_0000_0000_0000
        counter = 0xDEAD_BEEF_CAFE_BABE
        block = philox4x32_10(
            (
                counter & 0xFFFF_FFFF,
                counter >> 32,
                stream_id & 0xFFFF_FFFF,
                stream_id >> 32,
            ),
            (seed & 0xFFFF_FFFF, seed >> 32),
        )
        stream = construct_stream(stream_id=stream_id, seed=seed)

        # When: the complete counter block is addressed through its checked word offset
        observed = generate_words(stream, word_offset=counter * 4, word_count=4)

        # Then: random access reconstructs the complete block
        assert observed == block


class WhenTheLargestWordOffsetIsDecoded:
    def should_return_the_last_counter_and_lane(self) -> None:
        # Given: the largest offset in the 66-bit word domain
        word_offset = (1 << 66) - 1

        # When: the offset is split into its counter and lane
        observed = decode_word_offset(word_offset)

        # Then: it addresses lane three of the largest 64-bit counter
        assert observed == ((1 << 64) - 1, 3)


class WhenAWordRangeTouchesTheDomainBoundary:
    def should_allow_an_empty_range_at_the_last_offset(self) -> None:
        # Given: one registered parameter stream, the last offset, and a request for no words
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
        word_offset = (1 << 66) - 1

        # When: the empty range is generated
        observed = generate_words(stream, word_offset=word_offset, word_count=0)

        # Then: generation succeeds with no output
        assert observed == ()

    def should_allow_the_exact_remaining_range(self) -> None:
        # Given: one registered stream and a two-word request ending at the domain boundary
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
        word_count = 2

        # When: the complete remaining range is generated
        observed = generate_words(
            stream,
            word_offset=(1 << 66) - word_count,
            word_count=word_count,
        )

        # Then: both words match the frozen boundary KAT
        assert observed == (0x41A3_3495, 0x3CA5_C064)

    def should_match_the_fixed_registered_stream_prefix(self) -> None:
        # Given: the first registered parameter stream under seed zero
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)

        # When: the first four words are generated
        observed = generate_words(stream, word_offset=0, word_count=4)

        # Then: the architectural refactor preserves the exact fixed KAT
        assert observed == (0x587B_E05D, 0xCCEB_B3D7, 0x5DD6_29EF, 0xBECE_FE79)

    def should_refuse_a_range_extending_past_the_domain(self) -> None:
        # Given: one registered stream and a two-word request at the final valid offset
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
        word_offset = (1 << 66) - 1

        # When: generation validates the requested range
        # Then: it refuses the invalid word range
        with pytest.raises(RandomInputError, match="word range"):
            generate_words(stream, word_offset=word_offset, word_count=2)

    def should_refuse_a_boolean_word_count(self) -> None:
        # Given: one registered stream and a boolean where an unsigned word count is required
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)
        word_count = True

        # When: generation validates the count type
        # Then: it refuses the value with the unsigned-integer requirement
        with pytest.raises(RandomInputError, match="unsigned integer"):
            generate_words(stream, word_offset=0, word_count=word_count)


class WhenAWordIsConvertedToFull24Uniform:
    @pytest.mark.parametrize(
        ("word", "expected_bits"),
        (
            (0x0000_0000, 0x0000_0000),
            (0x0000_00FF, 0x0000_0000),
            (0x0000_0100, 0x3380_0000),
            (0x8000_0000, 0x3F00_0000),
            (0xFFFF_FFFF, 0x3F7F_FFFF),
        ),
        ids=("zero", "low-byte-truncation", "least-positive-step", "half", "maximum"),
    )
    def should_match_the_frozen_binary32_bits(self, word: int, expected_bits: int) -> None:
        # Given: the table supplies a source word and its frozen binary32 result

        # When: the word is converted through the full-24 mapping
        observed_bits = binary32_bits(uniform_fraction(word))

        # Then: the result is byte-exact
        assert observed_bits == expected_bits


def _configuration(*, output_bias: bool) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=3,
        intermediate_width=2,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=output_bias,
    )


class WhenMatrixOrdinalsAreDerivedFromTheRegistry:
    def should_match_the_closed_matrix_order(self) -> None:
        # Given: a graph configuration with the optional output bias enabled
        config = _configuration(output_bias=True)

        # When: every matrix parameter is assigned its random ordinal
        observed = {
            spec.name: random_matrix_ordinal(config, spec)
            for spec in parameter_specs(config)
            if spec.kind == "matrix_weight"
        }

        # Then: the ordinals follow the complete bias-independent matrix order
        assert observed == {
            "input_projection.weight": 0,
            "blocks.00000000.up_projection.weight": 1,
            "blocks.00000000.gate_projection.weight": 2,
            "blocks.00000000.down_projection.weight": 3,
            "output_projection.weight": 4,
        }


class WhenANormalAddressIsDerived:
    def should_use_the_attempt_pair_and_output_parity(self) -> None:
        # Given: an element whose attempt window starts at a frozen word offset
        base = 0x1800_0000_0000_0000 + 7 * 128

        # When: the first three attempts are mapped to word pairs and output parities
        first = normal_address(random_matrix_ordinal=7, element_index=11, sampler_attempt=0)
        second = normal_address(random_matrix_ordinal=7, element_index=11, sampler_attempt=1)
        third = normal_address(random_matrix_ordinal=7, element_index=11, sampler_attempt=2)

        # Then: the pair advances only after both parities have been consumed
        assert first == (base, 11, 0, 1)
        assert second == (base, 11, 2, 3)
        assert third == (base + 1, 11, 0, 1)


class WhenADiagnosticNormalIsSampled:
    def should_repeat_the_same_binary32_bits_for_the_same_address(self) -> None:
        # Given: a diagnostic math boundary and one indexed normal address
        normal_math = DiagnosticNormalMath()

        # When: the same address is converted twice
        first = normal_conversion(
            key=0x0123,
            random_matrix_ordinal=3,
            element_index=5,
            normal_math=normal_math,
        )
        second = normal_conversion(
            key=0x0123,
            random_matrix_ordinal=3,
            element_index=5,
            normal_math=normal_math,
        )

        # Then: both conversions return identical binary32 bits
        assert binary32_bits(first) == binary32_bits(second)

    def should_return_a_finite_value(self) -> None:
        # Given: a diagnostic math boundary and one indexed normal address
        normal_math = DiagnosticNormalMath()

        # When: the address is converted to a normal sample
        observed = normal_conversion(
            key=0x0123,
            random_matrix_ordinal=3,
            element_index=5,
            normal_math=normal_math,
        )

        # Then: the sampled value is finite
        assert np.isfinite(observed)


class WhenEveryNormalAttemptIsRejected:
    def should_refuse_after_the_bounded_attempt_window(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: every Marsaglia attempt is forced to reject its candidate
        rejected_attempt = Mock(return_value=None)
        monkeypatch.setattr(normal_module, "_marsaglia_attempt", rejected_attempt)

        # When: conversion consumes the complete attempt window
        with pytest.raises(
            NormalSamplerWindowExhaustedError, match="normal_sampler_window_exhausted"
        ):
            normal_conversion(
                key=0x0123,
                random_matrix_ordinal=3,
                element_index=5,
                normal_math=DiagnosticNormalMath(),
            )

        # Then: refusal occurs only after all frozen attempts were made
        assert rejected_attempt.call_count == _MAXIMUM_NORMAL_ATTEMPTS


class WhenParametersAreInitializedAcrossTheBiasToggle:
    def should_preserve_each_registry_order(self) -> None:
        # Given: biasless and biased configurations share one parameter seed
        biasless_config = _configuration(output_bias=False)
        biased_config = _configuration(output_bias=True)

        # When: both parameter registries are initialized
        initialization_input = authenticated_initialization_input()
        biasless = initialize_parameters(biasless_config, initialization_input)
        biased = initialize_parameters(biased_config, initialization_input)

        # Then: each result follows its configuration's registry order
        assert tuple(biasless) == tuple(spec.name for spec in parameter_specs(biasless_config))
        assert tuple(biased) == tuple(spec.name for spec in parameter_specs(biased_config))

    def should_preserve_the_shared_parameter_bytes(self) -> None:
        # Given: biasless and biased configurations share one parameter seed
        biasless_config = _configuration(output_bias=False)
        biased_config = _configuration(output_bias=True)

        # When: both parameter registries are initialized
        initialization_input = authenticated_initialization_input()
        biasless = initialize_parameters(biasless_config, initialization_input)
        biased = initialize_parameters(biased_config, initialization_input)

        # Then: enabling the bias does not perturb any shared parameter bytes
        for name, tensor in biasless.items():
            np.testing.assert_array_equal(tensor, biased[name])

    def should_fill_every_normalization_scale_with_binary32_one(self) -> None:
        # Given: a biased configuration and its frozen parameter seed
        biased_config = _configuration(output_bias=True)

        # When: its parameter registry is initialized
        biased = initialize_parameters(biased_config, authenticated_initialization_input())

        # Then: every normalization scale contains only binary32 one bits
        for name, tensor in biased.items():
            if name.endswith("normalization_scale"):
                assert set(tensor.view(np.uint32).flat) == {0x3F80_0000}


class WhenTheOutputBiasIsInitialized:
    def should_fill_it_with_binary32_zero(self) -> None:
        # Given: a configuration with its output bias enabled
        biased_config = _configuration(output_bias=True)

        # When: its parameter registry is initialized
        biased = initialize_parameters(biased_config, authenticated_initialization_input())

        # Then: every output-bias element contains binary32 zero bits
        assert set(biased["output_projection.bias"].view(np.uint32).flat) == {0x0000_0000}


class WhenInitializedParametersEnterTheCompleteGraph:
    def should_execute_forward_and_backward_with_finite_outputs(self) -> None:
        # Given: initialized parameters, an input batch, and a regression target
        config = _configuration(output_bias=True)
        workload = WorkloadConfiguration(batch_size=2, loss_identity="mean_squared_error")
        initialized = initialize_parameters(config, authenticated_initialization_input())
        input_tensor = np.array([[0.25, -0.5], [0.75, 0.125]], dtype=np.float32)
        target = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)

        # When: the complete graph runs forward and backward
        forward_result = forward(
            config,
            workload,
            initialized,
            input_tensor,
            CachedForwardRequest("initialized-batch", "c" * 64),
        )
        backward_result = backward(
            config,
            workload,
            initialized,
            forward_result,
            BackwardRequest(target, "c" * 64),
        )

        # Then: outputs are finite and gradients preserve the initialized registry
        assert np.isfinite(forward_result.output).all()
        assert np.isfinite(backward_result.loss)
        assert tuple(backward_result.gradient_registry.entries) == tuple(initialized)
