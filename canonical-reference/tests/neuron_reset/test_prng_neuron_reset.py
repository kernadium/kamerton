"""PRNG-001 explicit-neuron-reset address and sampler controls."""

from typing import cast
from unittest.mock import Mock

import numpy as np
import pytest

import kamerton_canonical.engine.initialization as initialization_module
import kamerton_canonical.random_number_generation.normal as normal_module
from kamerton_canonical.configuration import ModelConfiguration
from kamerton_canonical.engine import (
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    materialize_neuron_reset_weights,
)
from kamerton_canonical.random_number_generation import (
    DiagnosticNormalMath,
    NormalSamplerWindowExhaustedError,
    RandomInputError,
    binary32_bits,
    explicit_neuron_reset_address,
    explicit_neuron_reset_normal_conversion,
)
from tests.configuration.configuration_authority_support import authenticated_initialization_input

_MAXIMUM_NORMAL_ATTEMPTS = 256


def _neuron_reset_configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=False,
    )


class WhenTheFirstResetSliceIsAddressed:
    @pytest.mark.parametrize(
        ("random_matrix_ordinal", "element_index", "expected_stream"),
        (
            pytest.param(1, 2, 0x4000_0000_0000_0080, id="up-row"),
            pytest.param(2, 2, 0x4000_0000_0000_0100, id="gate-row"),
            pytest.param(3, 1, 0x4000_0000_0000_0180, id="down-column"),
        ),
    )
    def should_match_each_small_slice_address_kat(
        self,
        random_matrix_ordinal: int,
        element_index: int,
        expected_stream: int,
    ) -> None:
        # Given: the first reset generation and one frozen small-slice matrix element

        # When: attempt zero is mapped into the reserved reset domain
        address = explicit_neuron_reset_address(
            neuron_reset_generation=1,
            random_matrix_ordinal=random_matrix_ordinal,
            element_index=element_index,
            sampler_attempt=0,
        )

        # Then: stream, row-major counter, and lanes match the protected KAT
        assert address == (expected_stream, element_index, 0, 1)

    def should_preserve_attempt_parity_and_advance_the_attempt_pair(self) -> None:
        # Given: one up-row element in the first reset generation

        # When: attempts one and two are addressed
        attempt_one = explicit_neuron_reset_address(
            neuron_reset_generation=1,
            random_matrix_ordinal=1,
            element_index=2,
            sampler_attempt=1,
        )
        attempt_two = explicit_neuron_reset_address(
            neuron_reset_generation=1,
            random_matrix_ordinal=1,
            element_index=2,
            sampler_attempt=2,
        )

        # Then: attempt one uses the other lane pair and attempt two advances the stream
        assert attempt_one == (0x4000_0000_0000_0080, 2, 2, 3)
        assert attempt_two == (0x4000_0000_0000_0081, 2, 0, 1)

    @pytest.mark.parametrize(
        ("inputs", "expected"),
        (
            pytest.param(
                (2, 1, 2, 0),
                (0x4000_0008_F0D1_8180, 2, 0, 1),
                id="generation-stride",
            ),
            pytest.param(
                (30_023_997, 300_000_000, 4_611_686_014_132_420_608, 255),
                (0x4FFF_FFFD_2D8C_BC7F, 4_611_686_014_132_420_608, 2, 3),
                id="complete-domain-boundary",
            ),
        ),
    )
    def should_match_large_address_kats(
        self, inputs: tuple[int, int, int, int], expected: tuple[int, int, int, int]
    ) -> None:
        # Given: one generation, matrix, element, and attempt coordinate near a large boundary
        generation, ordinal, element, attempt = inputs

        # When: the address is evaluated with checked integer arithmetic
        address = explicit_neuron_reset_address(
            neuron_reset_generation=generation,
            random_matrix_ordinal=ordinal,
            element_index=element,
            sampler_attempt=attempt,
        )

        # Then: it matches the protected generation-stride or maximum-domain KAT
        assert address == expected


class WhenAResetAddressIsOutsideTheProtectedDomain:
    @pytest.mark.parametrize(
        ("overrides", "message"),
        (
            pytest.param(
                {"neuron_reset_generation": True}, "unsigned integer", id="bool-generation"
            ),
            pytest.param({"neuron_reset_generation": 0}, "generation is out of range", id="zero"),
            pytest.param(
                {"neuron_reset_generation": 30_023_998}, "out of range", id="generation-tail"
            ),
            pytest.param({"random_matrix_ordinal": 0}, "not an explicit", id="input-matrix"),
            pytest.param(
                {"random_matrix_ordinal": 300_000_001}, "out of range", id="output-matrix"
            ),
            pytest.param(
                {"element_index": 4_611_686_014_132_420_609},
                "element_index is out of range",
                id="element-tail",
            ),
            pytest.param(
                {"sampler_attempt": 256}, "sampler_attempt is out of range", id="attempt-tail"
            ),
        ),
    )
    def should_refuse_before_returning_an_address(
        self, overrides: dict[str, int], message: str
    ) -> None:
        # Given: one coordinate lies outside the complete PRNG-001 address domain
        values = {
            "neuron_reset_generation": 1,
            "random_matrix_ordinal": 1,
            "element_index": 0,
            "sampler_attempt": 0,
        }
        values.update(overrides)

        # When: the complete address is validated
        # Then: no partially valid tuple is returned
        with pytest.raises(RandomInputError, match=message):
            explicit_neuron_reset_address(**values)

    def should_refuse_a_drifted_reserved_stream_ceiling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the protected ceiling is mutated below the first lawful role stream
        monkeypatch.setattr(normal_module, "_NEURON_RESET_STREAM_MAXIMUM", 0x4000_0000_0000_007F)

        # When: the first lawful reset address is derived
        # Then: the mapping cannot silently escape the declared subdomain
        with pytest.raises(RandomInputError, match="stream mapping is out of range"):
            explicit_neuron_reset_address(
                neuron_reset_generation=1,
                random_matrix_ordinal=1,
                element_index=0,
                sampler_attempt=0,
            )


class WhenAResetNormalIsSampled:
    def should_repeat_the_same_bits_and_separate_generations(self) -> None:
        # Given: one exact reset element and the diagnostic strict-math boundary
        normal_math = DiagnosticNormalMath()

        def sample(generation: int) -> float:
            return explicit_neuron_reset_normal_conversion(
                key=0x0123,
                neuron_reset_generation=generation,
                random_matrix_ordinal=2,
                element_index=7,
                normal_math=normal_math,
            )

        # When: generation one is repeated and generation two is sampled
        first = sample(1)
        repeated = sample(1)
        second_generation = sample(2)

        # Then: the indexed value repeats and the generation participates in the address
        assert binary32_bits(first) == binary32_bits(repeated)
        assert binary32_bits(first) != binary32_bits(second_generation)

    def should_refuse_only_after_the_finite_attempt_window(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: every addressed Marsaglia candidate is rejected
        rejected_attempt = Mock(return_value=None)
        monkeypatch.setattr(normal_module, "_marsaglia_attempt_at_address", rejected_attempt)

        # When: the explicit reset sampler exhausts its complete window
        with pytest.raises(
            NormalSamplerWindowExhaustedError, match="normal_sampler_window_exhausted"
        ):
            explicit_neuron_reset_normal_conversion(
                key=0x0123,
                neuron_reset_generation=1,
                random_matrix_ordinal=1,
                element_index=0,
                normal_math=DiagnosticNormalMath(),
            )

        # Then: refusal occurs after exactly the protected 256 attempts
        assert rejected_attempt.call_count == _MAXIMUM_NORMAL_ATTEMPTS


class WhenACompleteResetSliceIsMaterialized:
    def should_use_the_three_role_ordinals_and_row_major_element_indices(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a D=2, F=3 slice and a sampler spy returning exact binary32 one
        calls: list[tuple[int, int, int]] = []

        def sample(
            *,
            key: int,
            neuron_reset_generation: int,
            random_matrix_ordinal: int,
            element_index: int,
            normal_math: object,
        ) -> float:
            del key, normal_math
            calls.append((neuron_reset_generation, random_matrix_ordinal, element_index))
            return 1.0

        monkeypatch.setattr(
            initialization_module, "explicit_neuron_reset_normal_conversion", sample
        )

        # When: block zero, intermediate one is privately materialized
        candidate = materialize_neuron_reset_weights(
            configuration=_neuron_reset_configuration(),
            initialization_input=authenticated_initialization_input(),
            slice_address=NeuronResetSliceAddress(
                block_number=0,
                intermediate_index=1,
                neuron_reset_generation=1,
            ),
        )

        # Then: up/gate rows and the down column use the protected role addresses
        assert calls == [
            (1, 1, 2),
            (1, 1, 3),
            (1, 2, 2),
            (1, 2, 3),
            (1, 3, 1),
            (1, 3, 4),
        ]
        expected_row = np.full(2, np.float32(1.0 / np.sqrt(2.0)), dtype=np.float32)
        expected_column = np.full(2, np.float32(1.0 / np.sqrt(3.0)), dtype=np.float32)
        np.testing.assert_array_equal(candidate.up_projection_row, expected_row)
        np.testing.assert_array_equal(candidate.gate_projection_row, expected_row)
        np.testing.assert_array_equal(candidate.down_projection_column, expected_column)
        assert (
            candidate.slice_address.block_number,
            candidate.slice_address.intermediate_index,
        ) == (0, 1)
        assert candidate.slice_address.neuron_reset_generation == 1

    def should_repeat_every_reset_weight_bit_for_the_same_generation(self) -> None:
        # Given: one authenticated slice coordinate under the strict sampler
        configuration = _neuron_reset_configuration()

        def materialize() -> NeuronResetWeightSlices:
            return materialize_neuron_reset_weights(
                configuration=configuration,
                initialization_input=authenticated_initialization_input(),
                slice_address=NeuronResetSliceAddress(
                    block_number=0,
                    intermediate_index=1,
                    neuron_reset_generation=1,
                ),
            )

        # When: the complete pure materializer is repeated
        first = materialize()
        second = materialize()

        # Then: all three independently addressed slices repeat byte for byte
        np.testing.assert_array_equal(first.up_projection_row, second.up_projection_row)
        np.testing.assert_array_equal(first.gate_projection_row, second.gate_projection_row)
        np.testing.assert_array_equal(first.down_projection_column, second.down_projection_column)


class WhenAResetSliceCoordinateIsInvalid:
    def should_refuse_a_foreign_address_type_before_sampling(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a foreign class with the public address name and a sampler that must stay untouched
        sampler = Mock(return_value=0.0)
        monkeypatch.setattr(
            initialization_module, "explicit_neuron_reset_normal_conversion", sampler
        )
        foreign_address_type = type("NeuronResetSliceAddress", (), {})
        foreign_address = cast(NeuronResetSliceAddress, foreign_address_type())

        # When: the foreign address reaches the complete-slice materializer
        with pytest.raises(RandomInputError, match="must be a NeuronResetSliceAddress"):
            materialize_neuron_reset_weights(
                configuration=_neuron_reset_configuration(),
                initialization_input=authenticated_initialization_input(),
                slice_address=foreign_address,
            )

        # Then: nominal validation refuses before any destination sampling
        sampler.assert_not_called()

    @pytest.mark.parametrize(
        ("overrides", "message"),
        (
            pytest.param({"block_number": True}, "unsigned integer", id="block-boolean"),
            pytest.param({"block_number": 1}, "block_number is out of range", id="block-range"),
            pytest.param(
                {"intermediate_index": 3},
                "intermediate_index is out of range",
                id="intermediate-range",
            ),
            pytest.param(
                {"neuron_reset_generation": 0},
                "generation is out of range",
                id="generation-zero",
            ),
        ),
    )
    def should_refuse_before_sampling_any_destination_element(
        self,
        overrides: dict[str, int],
        message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one invalid action coordinate and a sampler that must remain untouched
        sampler = Mock(return_value=0.0)
        monkeypatch.setattr(
            initialization_module, "explicit_neuron_reset_normal_conversion", sampler
        )
        values = {
            "block_number": 0,
            "intermediate_index": 1,
            "neuron_reset_generation": 1,
        }
        values.update(overrides)

        # When: the candidate is validated
        # Then: refusal precedes any destination sampling or partial return
        with pytest.raises(RandomInputError, match=message):
            materialize_neuron_reset_weights(
                configuration=_neuron_reset_configuration(),
                initialization_input=authenticated_initialization_input(),
                slice_address=NeuronResetSliceAddress(
                    block_number=values["block_number"],
                    intermediate_index=values["intermediate_index"],
                    neuron_reset_generation=values["neuron_reset_generation"],
                ),
            )
        sampler.assert_not_called()
