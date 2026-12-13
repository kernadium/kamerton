"""OPT-STATE-001 and OPT-AGE-001 AdamW32 known-answer tests."""

import inspect
import math
from collections.abc import Mapping
from copy import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.engine import GradientRegistry, parameter_specs
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    OptimizerState,
    OptimizerStepRequest,
    OptimizerStepResult,
    UpdateCohortAgeState,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)

_OUTPUT_WEIGHT = "output_projection.weight"
_OUTPUT_BIAS = "output_projection.bias"
_UINT64_MAXIMUM = 0xFFFF_FFFF_FFFF_FFFF
_COHORT_COUNT_MODEL_WIDTH_ONE = 5
_COHORT_COUNT_MODEL_WIDTH_TWO = 8
_TWO_STEP_UPDATE_COUNT = 2
_LONG_PRODUCT_AGE = 10_000


def _graph_configuration(*, model_width: int, output_bias: bool) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=1,
        model_width=model_width,
        intermediate_width=1,
        block_count=1,
        output_width=1,
        rms_epsilon=1.0e-6,
        output_bias=output_bias,
    )


def _optimizer_configuration() -> OptimizerConfiguration:
    return OptimizerConfiguration(
        optimizer_variant="adamw32",
        learning_rate=0.01,
        beta_one=0.9,
        beta_two=0.999,
        optimizer_epsilon=1.0e-8,
        weight_decay=0.1,
        variant_payload=OptimizerVariantPayload(),
    )


def _complete_registry(
    configuration: ModelConfiguration,
    overrides: Mapping[str, NDArray[np.float32]],
) -> dict[str, NDArray[np.float32]]:
    return {
        spec.name: overrides.get(spec.name, np.zeros(spec.shape, dtype=np.float32)).copy()
        for spec in parameter_specs(configuration)
    }


def _binary32_bits(values: NDArray[np.float32]) -> tuple[int, ...]:
    flattened = np.ascontiguousarray(values).reshape(-1)
    return tuple(int(value) for value in flattened.view(np.uint32))


def _biased_scalar_registry(
    configuration: ModelConfiguration, weight: float, bias: float
) -> dict[str, NDArray[np.float32]]:
    return _complete_registry(
        configuration,
        {
            _OUTPUT_WEIGHT: np.array([[weight]], dtype=np.float32),
            _OUTPUT_BIAS: np.array([bias], dtype=np.float32),
        },
    )


def _adamw32_payload(state: OptimizerState) -> AdamW32Payload:
    assert isinstance(state.payload, AdamW32Payload)
    return state.payload


def _state_bytes(state: OptimizerState) -> tuple[bytes, ...]:
    payload = _adamw32_payload(state)
    return (
        state.optimizer_variant.encode("ascii"),
        state.parameter_generation_id.encode("ascii"),
        str(state.cohort_ages.update_count).encode("ascii"),
        state.cohort_ages.first_beta_product.tobytes(order="C"),
        state.cohort_ages.second_beta_product.tobytes(order="C"),
        *(value.tobytes(order="C") for value in payload.first_moment.values()),
        *(value.tobytes(order="C") for value in payload.second_moment.values()),
    )


def _step_request(
    parameters: Mapping[str, NDArray[np.float32]],
    gradients: Mapping[str, NDArray[np.float32]],
    state: OptimizerState,
) -> OptimizerStepRequest:
    return OptimizerStepRequest(
        phase_context=OptimizerOnlyContext(),
        parameter_registry=parameters,
        gradient_registry=GradientRegistry(
            entries=gradients,
            source_parameter_generation_id=state.parameter_generation_id,
        ),
        optimizer_state=state,
        freeze_selection=ALL_COHORTS_ACTIVE,
    )


def _freeze_warm_output(
    graph: ModelConfiguration, optimizer: OptimizerConfiguration, request: OptimizerStepRequest
) -> OptimizerStepResult:
    before_parameters = tuple(value.tobytes() for value in request.parameter_registry.values())
    before_moments = _state_bytes(request.optimizer_state)[5:]
    frozen = apply_step(
        graph_configuration=graph,
        optimizer_configuration=optimizer,
        request=replace(request, freeze_selection=FreezeSelection(update_cohort_ordinals=("4",))),
    )
    # Warm output bytes survive; zero-gradient peers age without changing moments.
    assert (
        tuple(value.tobytes() for value in frozen.parameter_registry.values()) == before_parameters
    )
    assert _state_bytes(frozen.optimizer_state)[5:] == before_moments
    ages = frozen.optimizer_state.cohort_ages
    assert _binary32_bits(ages.first_beta_product) == (0x3F4F_5C28,) * 4 + (0x3F66_6666,)
    assert _binary32_bits(ages.second_beta_product) == (0x3F7F_7CFF,) * 4 + (0x3F7F_BE77,)
    assert ages.update_count == _TWO_STEP_UPDATE_COUNT
    return frozen


class WhenAdamW32AppliesTheProjectBOneStepVector:
    def should_match_every_frozen_binary32_bit(self) -> None:
        # Given: a two-element scalar KAT embedded in a complete GRAPH-001 registry
        graph_configuration = _graph_configuration(model_width=2, output_bias=False)
        optimizer_configuration = _optimizer_configuration()
        parameter_registry = _complete_registry(
            graph_configuration,
            {_OUTPUT_WEIGHT: np.array([[1.0, -2.0]], dtype=np.float32)},
        )
        gradient_registry = _complete_registry(
            graph_configuration,
            {_OUTPUT_WEIGHT: np.array([[0.5, -0.25]], dtype=np.float32)},
        )
        optimizer_state = create_state(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameter_registry,
        )

        # When: the canonical reference applies one decay-first AdamW32 update
        result = apply_step(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            request=_step_request(parameter_registry, gradient_registry, optimizer_state),
        )

        # Then: parameters, moments, products, and receipt equal the external KAT bits
        payload = _adamw32_payload(result.optimizer_state)
        cohort_ages = result.optimizer_state.cohort_ages
        assert isinstance(result, OptimizerStepResult)
        assert isinstance(cohort_ages, UpdateCohortAgeState)
        assert _binary32_bits(result.parameter_registry[_OUTPUT_WEIGHT]) == (
            0x3F7D_2F1B,
            0xBFFE_76C9,
        )
        assert _binary32_bits(payload.first_moment[_OUTPUT_WEIGHT]) == (
            0x3D4C_CCD0,
            0xBCCC_CCD0,
        )
        assert _binary32_bits(payload.second_moment[_OUTPUT_WEIGHT]) == (
            0x3983_1200,
            0x3883_1200,
        )
        assert (
            _binary32_bits(cohort_ages.first_beta_product)
            == (0x3F66_6666,) * _COHORT_COUNT_MODEL_WIDTH_TWO
        )
        assert (
            _binary32_bits(cohort_ages.second_beta_product)
            == (0x3F7F_BE77,) * _COHORT_COUNT_MODEL_WIDTH_TWO
        )
        assert cohort_ages.update_count == 1


class WhenAdamW32AppliesTheProjectBTwoStepVector:
    @pytest.mark.parametrize("freeze_middle", (False, True), ids=("continuous", "warm-resume"))
    def should_match_both_scalar_parameter_histories(self, freeze_middle: bool) -> None:
        # Given: a matrix-and-bias two-step fixture in a complete biased graph registry
        graph_configuration = _graph_configuration(model_width=1, output_bias=True)
        optimizer_configuration = _optimizer_configuration()
        parameter_registry = _biased_scalar_registry(graph_configuration, 1.0, 1.0)
        first_gradient_registry = _biased_scalar_registry(graph_configuration, 0.5, -0.25)
        second_gradient_registry = _biased_scalar_registry(graph_configuration, -0.125, 0.75)
        initial_state = create_state(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameter_registry,
        )

        # When: the complete registry receives the two sequential scalar updates
        first = apply_step(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            request=_step_request(parameter_registry, first_gradient_registry, initial_state),
        )
        if freeze_middle:
            first = _freeze_warm_output(
                graph_configuration,
                optimizer_configuration,
                _step_request(
                    first.parameter_registry, first_gradient_registry, first.optimizer_state
                ),
            )
        second = apply_step(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            request=_step_request(
                first.parameter_registry, second_gradient_registry, first.optimizer_state
            ),
        )

        # Then: step two reproduces the independent matrix-decay and bias-no-decay bit vector
        second_payload = _adamw32_payload(second.optimizer_state)
        assert (
            _binary32_bits(second.parameter_registry[_OUTPUT_WEIGHT]),
            _binary32_bits(second.parameter_registry[_OUTPUT_BIAS]),
            _binary32_bits(second_payload.first_moment[_OUTPUT_WEIGHT]),
            _binary32_bits(second_payload.first_moment[_OUTPUT_BIAS]),
            _binary32_bits(second_payload.second_moment[_OUTPUT_WEIGHT]),
            _binary32_bits(second_payload.second_moment[_OUTPUT_BIAS]),
        ) == (
            (0x3F7B_BAA0,),
            (0x3F80_A5BE,),
            (0x3D05_1EBA,),
            (0x3D57_0A41,),
            (0x398B_2192,),
            (0x3A23_D24E,),
        )
        checked_cohorts = 1 if freeze_middle else _COHORT_COUNT_MODEL_WIDTH_ONE
        assert (
            _binary32_bits(second.optimizer_state.cohort_ages.first_beta_product[-checked_cohorts:])
            == (0x3F4F_5C28,) * checked_cohorts
        )
        assert (
            _binary32_bits(
                second.optimizer_state.cohort_ages.second_beta_product[-checked_cohorts:]
            )
            == (0x3F7F_7CFF,) * checked_cohorts
        )
        assert (
            second.optimizer_state.cohort_ages.update_count
            == _TWO_STEP_UPDATE_COUNT + freeze_middle
        )


class WhenCohortProductsAdvanceSequentially:
    def should_match_the_frozen_age_vectors_and_subnormal_fixed_point(self) -> None:
        # Given: a fresh all-zero complete registry and independently frozen repeated-product bits
        graph_configuration = _graph_configuration(model_width=1, output_bias=False)
        optimizer_configuration = _optimizer_configuration()
        parameter_registry: Mapping[str, NDArray[np.float32]] = _complete_registry(
            graph_configuration, {}
        )
        gradient_registry = _complete_registry(graph_configuration, {})
        optimizer_state = create_state(
            graph_configuration=graph_configuration,
            optimizer_configuration=optimizer_configuration,
            parameter_registry=parameter_registry,
        )
        expected_by_age = {
            1: (0x3F66_6666, 0x3F7F_BE77),
            10: (0x3EB2_85F8, 0x3F7D_7397),
            100: (0x37DE_D005, 0x3F67_A088),
            963: (0x0000_0005, 0x3EC3_5CBB),
            964: (0x0000_0004, 0x3EC3_2AB8),
            965: (0x0000_0004, 0x3EC2_F8C2),
            1_000: (0x0000_0004, 0x3EBC_4335),
            _LONG_PRODUCT_AGE: (0x0000_0004, 0x383D_7ED2),
        }
        observed_by_age: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {}

        # When: each age is reached only by another complete AdamW32 apply, never by pow
        for age in range(1, _LONG_PRODUCT_AGE + 1):
            result = apply_step(
                graph_configuration=graph_configuration,
                optimizer_configuration=optimizer_configuration,
                request=_step_request(parameter_registry, gradient_registry, optimizer_state),
            )
            parameter_registry = result.parameter_registry
            optimizer_state = result.optimizer_state
            if age in expected_by_age:
                observed_by_age[age] = (
                    _binary32_bits(optimizer_state.cohort_ages.first_beta_product),
                    _binary32_bits(optimizer_state.cohort_ages.second_beta_product),
                )

        # Then: every cohort matches and beta-one reaches then retains its subnormal fixed point
        assert observed_by_age == {
            age: (
                (first_bits,) * _COHORT_COUNT_MODEL_WIDTH_ONE,
                (second_bits,) * _COHORT_COUNT_MODEL_WIDTH_ONE,
            )
            for age, (first_bits, second_bits) in expected_by_age.items()
        }
        assert optimizer_state.cohort_ages.update_count == _LONG_PRODUCT_AGE


class WhenOptimizerConfigurationLeavesItsClosedDomain:
    @pytest.mark.parametrize(
        ("learning_rate", "beta_one", "beta_two", "optimizer_epsilon", "weight_decay"),
        (
            (0.0, 0.9, 0.999, 1.0e-8, 0.1),
            (0.01, 1.0, 0.999, 1.0e-8, 0.1),
            (0.01, 0.9, 1.0, 1.0e-8, 0.1),
            (0.01, 0.9, 0.999, 0.0, 0.1),
            (0.01, 0.9, 0.999, 1.0e-8, -0.0),
            (0.01, 0.9, 0.999, 1.0e-8, -1.0),
            (1.0, 0.9, 0.999, 1.0e-8, 1.0),
            (float("inf"), 0.9, 0.999, 1.0e-8, 0.1),
            (1.0e100, 0.9, 0.999, 1.0e-8, 0.1),
            (10**10_000, 0.9, 0.999, 1.0e-8, 0.1),
            (0.01, math.nextafter(1.0, 0.0), 0.999, 1.0e-8, 0.1),
            (0.01, 0.9, 0.999, 1.0e-8, -1.0e-50),
            (True, 0.9, 0.999, 1.0e-8, 0.1),
        ),
        ids=(
            "zero-learning-rate",
            "beta-one-upper-bound",
            "beta-two-upper-bound",
            "zero-epsilon",
            "negative-zero-weight-decay",
            "negative-weight-decay",
            "decay-fraction-one",
            "nonfinite-learning-rate",
            "overflowing-learning-rate",
            "huge-integer-learning-rate",
            "beta-one-rounds-to-one",
            "weight-decay-rounds-to-negative-zero",
            "boolean-learning-rate",
        ),
    )
    def should_refuse_the_invalid_materialized_value(
        self,
        learning_rate: float,
        beta_one: float,
        beta_two: float,
        optimizer_epsilon: float,
        weight_decay: float,
    ) -> None:
        # Given: one out-of-domain value among otherwise valid required optimizer fields

        # When: the closed optimizer configuration materializes and validates every field
        # Then: it refuses rather than clamping, defaulting, or accepting negative zero
        with pytest.raises(CanonicalReferenceError):
            OptimizerConfiguration(
                optimizer_variant="adamw32",
                learning_rate=learning_rate,
                beta_one=beta_one,
                beta_two=beta_two,
                optimizer_epsilon=optimizer_epsilon,
                weight_decay=weight_decay,
                variant_payload=OptimizerVariantPayload(),
            )


class WhenOptimizerRecordsExposeConstructionBoundaries:
    def should_make_every_contract_field_keyword_only(self) -> None:
        # Given: every public optimizer record constructor
        record_types = (OptimizerConfiguration, AdamW32Payload, UpdateCohortAgeState)

        # When: their runtime signatures are inspected
        # Then: no contract field permits position-dependent construction
        for record_type in record_types:
            assert all(
                parameter.kind is inspect.Parameter.KEYWORD_ONLY
                for parameter in inspect.signature(record_type).parameters.values()
            )


class _ExtendedOptimizerState(OptimizerState):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
    hidden_state = True


def _extended_state(state: OptimizerState) -> OptimizerState:
    return _ExtendedOptimizerState(
        optimizer_variant=state.optimizer_variant,
        payload=state.payload,
        cohort_ages=state.cohort_ages,
        parameter_generation_id=state.parameter_generation_id,
    )


def _state_with_update_count(state: OptimizerState, update_count: int) -> OptimizerState:
    return replace(state, cohort_ages=replace(state.cohort_ages, update_count=update_count))


class WhenOptimizerStateLeavesItsClosedBoundary:
    def should_refuse_each_tag_or_count_failure_without_mutation(self) -> None:
        # Given: exact state plus four independently identified malformed variants
        graph = _graph_configuration(model_width=1, output_bias=False)
        optimizer = _optimizer_configuration()
        parameters = _complete_registry(graph, {})
        gradients = _complete_registry(graph, {})
        fresh = create_state(
            graph_configuration=graph,
            optimizer_configuration=optimizer,
            parameter_registry=parameters,
        )
        failures = (
            (_extended_state(fresh), "optimizer_state must be"),
            (replace(fresh, optimizer_variant="hybrid_blockwise_adamw8bit"), "variant"),
            (_state_with_update_count(fresh, -1), "fit uint64"),
            (_state_with_update_count(fresh, _UINT64_MAXIMUM), "overflow"),
        )
        request_bytes = (
            tuple(value.tobytes() for value in parameters.values()),
            tuple(value.tobytes() for value in gradients.values()),
        )
        # When: each state reaches apply preflight
        # Then: its specific reason fires and no borrowed request or state byte changes
        for malformed_state, match in failures:
            state_bytes = _state_bytes(malformed_state)
            with pytest.raises(CanonicalReferenceError, match=match):
                apply_step(
                    graph_configuration=graph,
                    optimizer_configuration=optimizer,
                    request=_step_request(parameters, gradients, malformed_state),
                )
            assert request_bytes == (
                tuple(value.tobytes() for value in parameters.values()),
                tuple(value.tobytes() for value in gradients.values()),
            )
            assert _state_bytes(malformed_state) == state_bytes
