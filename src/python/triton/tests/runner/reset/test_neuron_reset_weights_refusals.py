"""Given/When/Then refusals of python_triton's explicit-neuron-reset weight materialization.

Every row names the exact engine ParameterInitializationErrorCode, and a refused later
coordinate must leave the sampler untouched: PRNG-001 refuses the complete action before any
draw of any selected slice.
"""

from collections.abc import Callable

import pytest
from kamerton_python_shared.random_number_generation import (
    RandomInputError,
    ResetAddressError,
    ResetAddressErrorCode,
)

from kamerton_triton.engine import ParameterInitializationError, ParameterInitializationErrorCode
from kamerton_triton.engine.parameters.neuron_reset_weights import (
    materialize_neuron_reset_weights,
    plan_neuron_reset_slice,
)
from kamerton_triton.random_number_generation.neuron_reset_sampler import (
    NeuronResetNormalSampler,
)
from tests.runner.reset.neuron_reset_weights_test_support import (
    MAXIMUM_SEED,
    Coordinate,
    reset_coordinate,
    reset_model,
)


class WhenNeuronResetMaterializationIsRefused:
    @pytest.mark.parametrize(
        ("error", "expected_code"),
        (
            pytest.param(
                ResetAddressError(ResetAddressErrorCode.GENERATION_OUT_OF_RANGE, "generation"),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="generation",
            ),
            *(
                pytest.param(
                    ResetAddressError(code, code.value),
                    ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
                    id=code.value,
                )
                for code in (
                    ResetAddressErrorCode.MATRIX_ORDINAL_OUT_OF_RANGE,
                    ResetAddressErrorCode.BLOCK_COUNTER_OUT_OF_RANGE,
                    ResetAddressErrorCode.SAMPLER_ATTEMPT_OUT_OF_RANGE,
                )
            ),
            pytest.param(
                RandomInputError("unknown address refusal"),
                ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
                id="other-reference-refusal",
            ),
        ),
        ids=(
            "generation",
            "matrix_ordinal_out_of_range",
            "block_counter_out_of_range",
            "sampler_attempt_out_of_range",
            "other-reference-refusal",
        ),
    )
    def should_preserve_engine_refusal_code_when_family_address_admission_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
        error: ValueError,
        expected_code: ParameterInitializationErrorCode,
    ) -> None:
        # Given: an admitted model and an explicitly injected family address refusal.
        def refuse(*_args: object) -> None:
            raise error

        monkeypatch.setattr(
            "kamerton_triton.engine.parameters.neuron_reset_weights.plan_host_reset_parameters",
            refuse,
        )
        # When: the engine applies only its stable refusal policy, without a local range check.
        with pytest.raises(ParameterInitializationError) as captured:
            plan_neuron_reset_slice(reset_model((2, 3, 1)), reset_coordinate((0, 0, 1)))
        # Then: generation exhaustion stays invalid input; every other RNG refusal stays failure.
        assert captured.value.code is expected_code

    @pytest.mark.parametrize(
        ("parameter_seed", "coordinates", "expected_code"),
        [
            pytest.param(
                0,
                ((1, 0, 1),),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="wrong_block",
            ),
            pytest.param(
                0,
                ((0, 3, 1),),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="out_of_range_neuron",
            ),
            pytest.param(
                0,
                ((0, -1, 1),),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="negative_neuron",
            ),
            pytest.param(
                0,
                ((True, 0, 1),),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="boolean_block",
            ),
            pytest.param(
                0,
                ((0, 0, 0),),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="zero_generation",
            ),
            pytest.param(
                0,
                ((0, 0, 30_023_998),),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="prng001_next_generation",
            ),
            pytest.param(
                -1,
                ((0, 0, 1),),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="negative_seed",
            ),
            pytest.param(
                MAXIMUM_SEED + 1,
                ((0, 0, 1),),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="seed_past_unsigned_64",
            ),
            pytest.param(
                True,
                ((0, 0, 1),),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="boolean_seed",
            ),
            pytest.param(
                0,
                (),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="no_coordinates",
            ),
        ],
    )
    def should_refuse_with_engine_code_when_input_leaves_its_domain(
        self,
        parameter_seed: int,
        coordinates: tuple[Coordinate, ...],
        expected_code: ParameterInitializationErrorCode,
    ) -> None:
        # Given: the PRNG-001 small-slice model and one out-of-domain seed or coordinate
        model = reset_model((2, 3, 1))

        # When: materialization is requested
        with pytest.raises(ParameterInitializationError) as captured:
            materialize_neuron_reset_weights(
                model,
                parameter_seed,
                tuple(reset_coordinate(values) for values in coordinates),
            )

        # Then: the engine names the violated rule
        assert captured.value.code is expected_code

    @pytest.mark.parametrize(
        ("model", "coordinates", "expected_code"),
        [
            pytest.param(
                object(),
                (reset_coordinate((0, 0, 1)),),
                ParameterInitializationErrorCode.INVALID_CONFIGURATION,
                id="foreign_model",
            ),
            pytest.param(
                reset_model((2, 3, 1)),
                [reset_coordinate((0, 0, 1))],
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="mutable_coordinate_list",
            ),
            pytest.param(
                reset_model((2, 3, 1)),
                ((0, 0, 1),),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="untyped_coordinate",
            ),
        ],
    )
    def should_refuse_with_engine_code_when_an_input_has_a_foreign_type(
        self,
        model: object,
        coordinates: object,
        expected_code: ParameterInitializationErrorCode,
    ) -> None:
        # Given: a foreign model or coordinate carrier in place of the typed authority
        # When: materialization is requested
        with pytest.raises(ParameterInitializationError) as captured:
            materialize_neuron_reset_weights(
                model,  # type: ignore[arg-type]  # negative control: foreign model carrier
                0,
                coordinates,  # type: ignore[arg-type]  # negative control: foreign coordinates
            )

        # Then: the engine refuses before any plan or sample exists
        assert captured.value.code is expected_code

    @pytest.mark.parametrize(
        ("coordinates", "expected_code"),
        [
            pytest.param(
                ((0, 0, 1), (0, 3, 1)),
                ParameterInitializationErrorCode.PLAN_MISMATCH,
                id="later_neuron_outside_plan",
            ),
            pytest.param(
                ((0, 0, 1), (0, 2, 30_023_998)),
                ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
                id="later_generation_exhausted",
            ),
        ],
    )
    def should_sample_nothing_when_a_later_coordinate_is_refused(
        self,
        monkeypatch: pytest.MonkeyPatch,
        coordinates: tuple[Coordinate, ...],
        expected_code: ParameterInitializationErrorCode,
    ) -> None:
        # Given: a valid first coordinate followed by one the complete action must refuse
        calls: list[tuple[int, ...]] = []
        original: Callable[..., int] = NeuronResetNormalSampler.sample_bits

        def counted(sampler: NeuronResetNormalSampler, *arguments: int) -> int:
            calls.append(arguments)
            return original(sampler, *arguments)

        monkeypatch.setattr(NeuronResetNormalSampler, "sample_bits", counted)

        # When: both are requested together
        with pytest.raises(ParameterInitializationError) as captured:
            materialize_neuron_reset_weights(
                reset_model((2, 3, 1)),
                0,
                tuple(reset_coordinate(values) for values in coordinates),
            )

        # Then: PRNG-001 refusal happens before any draw of any selected slice
        assert captured.value.code is expected_code
        assert calls == []
