"""Negative controls for PRNG-001 addressing and GRAPH-001 initialization roles."""

from typing import Literal, cast

import pytest

import kamerton_canonical.engine.initialization as initialization_module
import kamerton_canonical.random_number_generation.normal as normal_module
from kamerton_canonical import (
    random_number_generation,
)
from kamerton_canonical.configuration import (
    ModelConfiguration,
)
from kamerton_canonical.engine import (
    ParameterKind,
    ParameterRole,
    ParameterSpec,
    random_matrix_ordinal,
)
from kamerton_canonical.engine.initialization_scale import effective_scale
from kamerton_canonical.random_number_generation import (
    CanonicalNormalMath,
    RandomInputError,
    RandomStream,
    construct_stream,
    generate_words,
    normal_address,
)

type InitializationOperation = Literal["ordinal", "effective_scale"]
type PrngRefusalCase = Literal[
    "word_range_addition_overflow",
    "word_offset_out_of_range",
    "normal_stream_ceiling_drift",
]


class WhenTheRandomNumberGenerationFacadeIsImported:
    def should_export_only_registered_stream_and_frozen_conversion_operations(self) -> None:
        # Given: the complete concern-owned public surface in intentional order
        expected_names = (
            "CanonicalNormalMath",
            "DiagnosticNormalMath",
            "NormalMath",
            "NormalSamplerWindowExhaustedError",
            "RandomInputError",
            "RandomStream",
            "binary32_bits",
            "construct_stream",
            "decode_word_offset",
            "explicit_neuron_reset_address",
            "explicit_neuron_reset_normal_conversion",
            "generate_words",
            "normal_address",
            "normal_conversion",
            "philox4x32_10",
            "uniform_fraction",
        )

        # When: the facade's declared exports are observed
        observed_names = tuple(random_number_generation.__all__)

        # Then: no raw stream word operation or compatibility alias is public
        assert observed_names == expected_names
        assert not hasattr(random_number_generation, "philox_word_at")
        assert not hasattr(random_number_generation, "full24_uniform")


def configuration() -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=3,
        intermediate_width=2,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=True,
    )


class WhenInitializationReceivesASpecOutsideTheOperationDomain:
    @pytest.mark.parametrize(
        ("operation", "spec", "message"),
        (
            pytest.param(
                "ordinal",
                ParameterSpec(
                    name="blocks.00000000.up_projection.weight",
                    shape=(2, 3),
                    kind="matrix_weight",
                    role="block_up_projection_weight",
                    block_number=None,
                ),
                "out-of-range block number",
                id="missing-block-number",
            ),
            pytest.param(
                "ordinal",
                ParameterSpec(
                    name="blocks.00000001.up_projection.weight",
                    shape=(2, 3),
                    kind="matrix_weight",
                    role="block_up_projection_weight",
                    block_number=1,
                ),
                "out-of-range block number",
                id="out-of-range-block-number",
            ),
            pytest.param(
                "ordinal",
                ParameterSpec(
                    name="final_normalization.normalization_scale",
                    shape=(3,),
                    kind="normalization_scale",
                    role="final_normalization_scale",
                    block_number=None,
                ),
                "not a random GRAPH-001 matrix",
                id="nonrandom-matrix-ordinal",
            ),
            pytest.param(
                "effective_scale",
                ParameterSpec(
                    name="final_normalization.normalization_scale",
                    shape=(3,),
                    kind="normalization_scale",
                    role="final_normalization_scale",
                    block_number=None,
                ),
                "has no random-matrix scale",
                id="nonrandom-matrix-scale",
            ),
        ),
    )
    def should_refuse_with_the_explicit_initialization_taxonomy(
        self,
        operation: InitializationOperation,
        spec: ParameterSpec,
        message: str,
    ) -> None:
        # Given: the table supplies a registry spec outside one initialization operation's domain

        # When: the selected initialization operation validates the supplied spec
        # Then: it refuses with its explicit domain error
        with pytest.raises(ValueError, match=message):
            if operation == "ordinal":
                random_matrix_ordinal(configuration(), spec)
            else:
                effective_scale(configuration(), spec)


class WhenAPrngBoundaryIsViolated:
    @pytest.mark.parametrize(
        ("refusal_case", "message"),
        (
            pytest.param(
                "word_range_addition_overflow",
                "addition overflows unsigned 128-bit arithmetic",
                id="word-range-addition-overflow",
            ),
            pytest.param(
                "word_offset_out_of_range",
                "word_offset is out of range",
                id="word-offset-out-of-range",
            ),
            pytest.param(
                "normal_stream_ceiling_drift",
                "normal stream mapping is out of range",
                id="normal-stream-ceiling-drift",
            ),
        ),
    )
    def should_refuse_before_returning_random_data(
        self,
        refusal_case: PrngRefusalCase,
        message: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an invalid word range, offset, or one-step drift in the frozen stream ceiling
        if refusal_case == "normal_stream_ceiling_drift":
            monkeypatch.setattr(normal_module, "_NORMAL_STREAM_MAXIMUM", 0x1800_0008_F0D1_80FE)
        stream = construct_stream(stream_id=0x1000_0000_0000_0000, seed=0)

        # When: the selected PRNG boundary validates the request
        # Then: it refuses with its explicit address taxonomy
        with pytest.raises(RandomInputError, match=message):
            if refusal_case == "word_range_addition_overflow":
                generate_words(
                    stream,
                    word_offset=(1 << 128) - 1,
                    word_count=1,
                )
            elif refusal_case == "word_offset_out_of_range":
                generate_words(stream, word_offset=1 << 66, word_count=0)
            else:
                normal_address(
                    random_matrix_ordinal=300_000_001,
                    element_index=0,
                    sampler_attempt=255,
                )


class WhenARandomStreamIsConstructed:
    @pytest.mark.parametrize(
        "stream_id",
        (
            pytest.param(0x1000_0000_0000_0000, id="parameter-uniform"),
            pytest.param(0x1800_0008_F0D1_80FF, id="parameter-normal-boundary"),
            pytest.param(0x2000_0000_0000_0006, id="input-data"),
            pytest.param(0x3000_0000_0000_0006, id="target"),
            pytest.param(0x4FFF_FFFD_2D8C_BCFF, id="neuron-reset-subdomain-boundary"),
            pytest.param(0x5000_0000_0000_0006, id="case-generation"),
        ),
    )
    def should_accept_each_registered_identity_class(self, stream_id: int) -> None:
        # Given: one exact identity assigned by the active PRNG-001 or SCEN-001 registry

        # When: the public constructor validates its domain and assignment
        stream = construct_stream(stream_id, 0)

        # Then: the immutable stream retains the exact numeric identity and seed
        assert (stream.stream_id, stream.seed) == (stream_id, 0)

    @pytest.mark.parametrize(
        "stream_id",
        (
            pytest.param(0, id="outside-registered-domains"),
            pytest.param(0x2000_0000_0000_0002, id="unconsumed-input-ordinal"),
            pytest.param(0x4FFF_FFFD_2D8C_BD00, id="unassigned-neuron-reset-tail"),
        ),
    )
    def should_refuse_an_unregistered_numeric_identity(self, stream_id: int) -> None:
        # Given: a numeric value has no immutable assignment in the active stream registry

        # When: public stream construction validates the identity
        # Then: the value cannot become a raw generation surface
        with pytest.raises(RandomInputError, match="not a registered stream identity"):
            construct_stream(stream_id=stream_id, seed=0)

    def should_refuse_direct_random_stream_construction(self) -> None:
        # Given: a caller bypasses the registered construction operation

        # When: the public value type is invoked directly
        # Then: it points callers back to the only validated construction boundary
        with pytest.raises(RandomInputError, match="created by construct_stream"):
            RandomStream(seed=0, stream_id=0x1000_0000_0000_0000)


class WhenAParameterSpecCarriesAnImpossibleClosedTag:
    @pytest.mark.parametrize(
        "operation",
        (
            pytest.param("ordinal", id="ordinal-role"),
            pytest.param("initialize", id="initialization-kind"),
        ),
    )
    def should_refuse_at_the_exhaustive_match_boundary(self, operation: str) -> None:
        # Given: one runtime tag outside the statically closed parameter domains
        spec = ParameterSpec(
            name="foreign.weight",
            shape=(1, 1),
            kind=(
                "matrix_weight" if operation == "ordinal" else cast(ParameterKind, "foreign_kind")
            ),
            role=(
                cast(ParameterRole, "foreign_role")
                if operation == "ordinal"
                else "input_projection_weight"
            ),
            block_number=None,
        )

        # When: an exhaustive closed-tag match receives the foreign tag
        # Then: the supposedly unreachable branch refuses immediately
        with pytest.raises(AssertionError):
            if operation == "ordinal":
                random_matrix_ordinal(configuration(), spec)
            else:
                initialization_module._initialize_parameter(
                    configuration(), 0x0123_4567_89AB_CDEF, spec, CanonicalNormalMath()
                )
