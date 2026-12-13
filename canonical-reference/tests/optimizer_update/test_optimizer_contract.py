"""Adversarial contract controls for canonical AdamW32 state and ownership."""

from collections.abc import Mapping
from copy import replace
from typing import Literal, cast

import numpy as np
import pytest
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariantPayload,
)
from kamerton_canonical.engine import GradientRegistry
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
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
from tests.configuration.optimizer_configuration_support import (
    optimizer_configuration as _optimizer_configuration,
)

type Registry = dict[str, NDArray[np.float32]]
type RegistryBytes = tuple[tuple[str, bytes], ...]
type StateBytes = tuple[bytes, bytes, bytes, bytes, bytes, RegistryBytes, RegistryBytes]
type MomentFailure = Literal["missing_first", "second_dtype", "second_shape", "negative_second"]

_COHORT_COUNT, _HIGH_UPDATE_COUNT = 11, 10_000
_PARAMETER_CASES: tuple[tuple[str, tuple[int, ...], tuple[int, ...], bool], ...] = (
    ("input_projection.weight", (2, 2), (0, 0, 1, 1), True),
    ("blocks.00000000.normalization_scale", (2,), (2, 3), True),
    ("blocks.00000000.up_projection.weight", (3, 2), (4, 4, 5, 5, 6, 6), True),
    ("blocks.00000000.gate_projection.weight", (3, 2), (4, 4, 5, 5, 6, 6), True),
    ("blocks.00000000.down_projection.weight", (2, 3), (4, 5, 6, 4, 5, 6), True),
    ("final_normalization.normalization_scale", (2,), (7, 8), True),
    ("output_projection.weight", (2, 2), (9, 9, 10, 10), True),
    ("output_projection.bias", (2,), (9, 10), False),
)
_COHORT_PARAMETER_BITS = (
    *(0xBD81_28BE, 0xBD84_DE8D, 0xBD88_D316, 0xBD8D_0CD3),
    *(0xBD91_932E, 0xBD96_6EA6, 0xBD9B_A90C, 0xBDA1_4DC2),
    *(0xBDA7_6A0F, 0xBDAE_0D89, 0xBDB5_4A9D),
)
_ONES32 = np.ones(_COHORT_COUNT, dtype=np.float32)
_PRODUCT_FAILURES = (
    (_ONES32.astype(np.float64), _ONES32, "first_beta_product.*dtype float32"),
    (_ONES32, _ONES32[:-1], "second_beta_product.*shape"),
    (_ONES32, np.full_like(_ONES32, np.nan), "second_beta_product.*finite"),
    (_ONES32, np.full_like(_ONES32, -0.0), "second_beta_product.*positive"),
    (np.full_like(_ONES32, 1.25), _ONES32, "first_beta_product.*in \\[0,1\\]"),
)


class _ExtendedVariantPayload(OptimizerVariantPayload):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
    hidden_configuration = True


class _ExtendedCohortAges(UpdateCohortAgeState):  # type: ignore[misc]  # negative control: runtime closed-record refusal probe
    authoritative_global_product = 0.5


def _graph_configuration(*, output_bias: bool = True) -> ModelConfiguration:
    return ModelConfiguration(
        input_width=2,
        model_width=2,
        intermediate_width=3,
        block_count=1,
        output_width=2,
        rms_epsilon=1.0e-6,
        output_bias=output_bias,
    )


def _registry(value: float, *, output_bias: bool = True) -> Registry:
    return {
        name: np.full(shape, value, dtype=np.float32)
        for name, shape, _, _ in _PARAMETER_CASES
        if output_bias or name != "output_projection.bias"
    }


def _fresh_state(
    parameters: Mapping[str, NDArray[np.float32]],
    *,
    graph: ModelConfiguration | None = None,
    optimizer: OptimizerConfiguration | None = None,
) -> OptimizerState:
    return create_state(
        graph_configuration=graph or _graph_configuration(),
        optimizer_configuration=optimizer or _optimizer_configuration(),
        parameter_registry=parameters,
    )


def _registry_bytes(registry: Mapping[str, NDArray[np.float32]]) -> RegistryBytes:
    return tuple((name, tensor.tobytes(order="C")) for name, tensor in registry.items())


def _state_bytes(state: OptimizerState) -> StateBytes:
    return (
        state.optimizer_variant.encode("ascii"),
        state.parameter_generation_id.encode("ascii"),
        state.cohort_ages.update_count.to_bytes(8, byteorder="little"),
        state.cohort_ages.first_beta_product.tobytes(order="C"),
        state.cohort_ages.second_beta_product.tobytes(order="C"),
        _registry_bytes(cast(AdamW32Payload, state.payload).first_moment),
        _registry_bytes(cast(AdamW32Payload, state.payload).second_moment),
    )


def _request_bytes(
    parameters: Mapping[str, NDArray[np.float32]],
    gradients: Mapping[str, NDArray[np.float32]],
    state: OptimizerState,
) -> tuple[RegistryBytes, RegistryBytes, StateBytes]:
    return _registry_bytes(parameters), _registry_bytes(gradients), _state_bytes(state)


def _apply(
    parameters: Mapping[str, NDArray[np.float32]],
    gradients: Mapping[str, NDArray[np.float32]],
    state: OptimizerState,
    *,
    graph: ModelConfiguration | None = None,
    optimizer: OptimizerConfiguration | None = None,
) -> OptimizerStepResult:
    return apply_step(
        graph_configuration=graph or _graph_configuration(),
        optimizer_configuration=optimizer or _optimizer_configuration(),
        request=OptimizerStepRequest(
            phase_context=OptimizerOnlyContext(),
            parameter_registry=parameters,
            gradient_registry=GradientRegistry(
                entries=gradients,
                source_parameter_generation_id=state.parameter_generation_id,
            ),
            optimizer_state=state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        ),
    )


def _assert_apply_refuses_without_mutation(
    *,
    parameters: Registry,
    gradients: Registry,
    state: OptimizerState,
    match: str,
) -> None:
    before = _request_bytes(parameters, gradients, state)
    with pytest.raises(CanonicalReferenceError, match=match):
        _apply(parameters, gradients, state)
    assert _request_bytes(parameters, gradients, state) == before


def _binary32_bits(tensor: NDArray[np.float32]) -> tuple[int, ...]:
    return tuple(int(value) for value in np.ascontiguousarray(tensor).view(np.uint32).reshape(-1))


class WhenAClosedOptimizerRecordIsExtended:
    def should_refuse_hidden_configuration_or_age_authority(self) -> None:
        # Given: subclasses that carry a hidden configuration or global age
        parameters = _registry(0.0)
        gradients = _registry(0.0)
        optimizer = _optimizer_configuration()
        state = _fresh_state(parameters)
        extended_ages = _ExtendedCohortAges(
            first_beta_product=state.cohort_ages.first_beta_product,
            second_beta_product=state.cohort_ages.second_beta_product,
            update_count=state.cohort_ages.update_count,
        )
        # When: either subclass reaches the consuming boundary
        # Then: it is refused rather than preserving hidden authority
        with pytest.raises(CanonicalReferenceError, match="empty closed optimizer record"):
            replace(optimizer, variant_payload=_ExtendedVariantPayload())
        with pytest.raises(CanonicalReferenceError, match="tagged payload or age record"):
            _apply(parameters, gradients, replace(state, cohort_ages=extended_ages))


class WhenCohortOwnershipSelectsBiasCorrections:
    def should_match_every_independently_frozen_parameter_bit(self) -> None:
        # Given: distinct products for all eleven explicit D=2,F=3,L=1,O=2 cohorts
        graph = _graph_configuration()
        optimizer = replace(
            _optimizer_configuration(),
            learning_rate=0.125,
            beta_one=0.5,
            beta_two=0.25,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        )
        parameters = _registry(0.0)
        gradients = _registry(1.0)
        state = _fresh_state(parameters, graph=graph, optimizer=optimizer)
        state = replace(
            state,
            cohort_ages=UpdateCohortAgeState(
                first_beta_product=np.arange(_COHORT_COUNT, dtype=np.float32) / np.float32(16),
                second_beta_product=np.arange(_COHORT_COUNT, dtype=np.float32) / np.float32(32),
                update_count=37,
            ),
        )
        # When: both conditional inventories validate and one update consumes the corrections
        _fresh_state(
            _registry(0.0, output_bias=False), graph=_graph_configuration(output_bias=False)
        )
        result = _apply(parameters, gradients, state, graph=graph, optimizer=optimizer)
        # Then: every element follows the independently enumerated cohort-to-parameter map
        for name, _, cohort_ordinals, _ in _PARAMETER_CASES:
            expected = tuple(_COHORT_PARAMETER_BITS[index] for index in cohort_ordinals)
            assert _binary32_bits(result.parameter_registry[name]) == expected


class WhenUpdateCountDiffersFromCohortProducts:
    def should_leave_every_numeric_result_under_product_authority(self) -> None:
        # Given: identical explicit products paired with two unrelated diagnostic receipts
        parameters = _registry(0.0)
        gradients = _registry(1.0)
        fresh = _fresh_state(parameters)
        products = np.full(_COHORT_COUNT, 0.5, dtype=np.float32)
        ages = replace(
            fresh.cohort_ages,
            first_beta_product=products,
            second_beta_product=products,
        )
        low_count = replace(fresh, cohort_ages=replace(ages, update_count=0))
        high_count = replace(fresh, cohort_ages=replace(ages, update_count=_HIGH_UPDATE_COUNT))
        # When: both states apply the same update
        low_result = _apply(parameters, gradients, low_count)
        high_result = _apply(parameters, gradients, high_count)

        # Then: count changes only its receipt and never bias correction
        assert _registry_bytes(low_result.parameter_registry) == _registry_bytes(
            high_result.parameter_registry
        )
        assert low_result.optimizer_state.cohort_ages.update_count == 1
        assert high_result.optimizer_state.cohort_ages.update_count == _HIGH_UPDATE_COUNT + 1


class WhenZeroGradientsUpdateEveryDecayRole:
    def should_decay_all_matrices_and_norm_scales_but_not_output_bias(self) -> None:
        # Given: every parameter is one and every gradient and moment is zero
        parameters = _registry(1.0)
        gradients = _registry(0.0)
        optimizer = replace(_optimizer_configuration(), learning_rate=0.25, weight_decay=0.5)
        state = _fresh_state(parameters, optimizer=optimizer)

        # When: a decay-first update is applied
        result = _apply(parameters, gradients, state, optimizer=optimizer)

        # Then: the explicit role table alone selects the bias exception
        for name, shape, _, decays in _PARAMETER_CASES:
            expected = 0.875 if decays else 1.0
            np.testing.assert_array_equal(
                result.parameter_registry[name], np.full(shape, expected, dtype=np.float32)
            )


class WhenAdamW32PublishesSuccessfulState:
    def should_publish_nonaliasing_permanently_readonly_snapshots(self) -> None:
        # Given: mutable borrowed request arrays and one immutable fresh state
        parameters = _registry(1.0)
        gradients = _registry(0.0)
        state = _fresh_state(parameters)
        before = _request_bytes(parameters, gradients, state)
        # When: the update publishes a complete result
        result = _apply(parameters, gradients, state)
        # Then: inputs stay unchanged; published arrays never alias and remain readonly
        assert _request_bytes(parameters, gradients, state) == before
        borrowed = (
            *parameters.values(),
            *gradients.values(),
            *cast(AdamW32Payload, state.payload).first_moment.values(),
            *cast(AdamW32Payload, state.payload).second_moment.values(),
            state.cohort_ages.first_beta_product,
            state.cohort_ages.second_beta_product,
        )
        result_tensors = (
            *result.parameter_registry.values(),
            *cast(AdamW32Payload, result.optimizer_state.payload).first_moment.values(),
            *cast(AdamW32Payload, result.optimizer_state.payload).second_moment.values(),
            result.optimizer_state.cohort_ages.first_beta_product,
            result.optimizer_state.cohort_ages.second_beta_product,
        )
        published = (
            *cast(AdamW32Payload, state.payload).first_moment.values(),
            *cast(AdamW32Payload, state.payload).second_moment.values(),
        )
        published += (
            state.cohort_ages.first_beta_product,
            state.cohort_ages.second_beta_product,
            *result_tensors,
        )
        for tensor in published:
            assert not tensor.flags.writeable
            with pytest.raises(ValueError):
                tensor.setflags(write=True)
        assert all(
            not np.shares_memory(result_tensor, source)
            for result_tensor in result_tensors
            for source in borrowed
        )


class WhenFiniteArithmeticOverflowsLate:
    def should_refuse_at_the_named_primitive_without_mutation(self) -> None:
        # Given: finite input whose binary32 gradient square overflows
        parameters = _registry(0.0)
        gradients = _registry(0.0)
        gradients["output_projection.weight"].fill(np.finfo(np.float32).max)
        state = _fresh_state(parameters)

        # When: the named reference primitive becomes nonfinite
        # Then: typed refusal occurs and no borrowed byte changes
        _assert_apply_refuses_without_mutation(
            parameters=parameters,
            gradients=gradients,
            state=state,
            match="gradient square must contain only finite values",
        )


class WhenCohortProductStateIsMalformed:
    @pytest.mark.parametrize(
        ("first_product", "second_product", "match"),
        _PRODUCT_FAILURES,
        ids=("dtype", "shape", "nonfinite", "negative-zero", "range"),
    )
    def should_refuse_the_specific_product_invariant_without_mutation(
        self,
        first_product: NDArray[np.generic],
        second_product: NDArray[np.generic],
        match: str,
    ) -> None:
        # Given: one malformed product vector in an otherwise valid request
        parameters = _registry(0.0)
        gradients = _registry(0.0)
        state = _fresh_state(parameters)
        malformed_ages = UpdateCohortAgeState(
            first_beta_product=first_product,  # type: ignore[arg-type]  # negative control: runtime refusal probe
            second_beta_product=second_product,  # type: ignore[arg-type]  # negative control: runtime refusal probe
            update_count=0,
        )

        # When: the state is validated before update construction
        # Then: the named invariant refuses and every borrowed byte remains unchanged
        _assert_apply_refuses_without_mutation(
            parameters=parameters,
            gradients=gradients,
            state=replace(state, cohort_ages=malformed_ages),
            match=match,
        )


class WhenMomentStateIsMalformed:
    @pytest.mark.parametrize(
        ("failure", "match"),
        (
            ("missing_first", "parameter names or order"),
            ("second_dtype", "output_projection.weight.*dtype float32"),
            ("second_shape", "output_projection.weight.*shape"),
            ("negative_second", "second_moment entries must be nonnegative"),
        ),
        ids=("first-names", "second-dtype", "second-shape", "negative-second"),
    )
    def should_refuse_the_specific_moment_invariant_without_mutation(
        self, failure: MomentFailure, match: str
    ) -> None:
        # Given: one malformed moment mapping in an otherwise valid request
        parameters = _registry(0.0)
        gradients = _registry(0.0)
        state = _fresh_state(parameters)
        first_moment = dict(cast(AdamW32Payload, state.payload).first_moment)
        second_moment = dict(cast(AdamW32Payload, state.payload).second_moment)
        if failure == "missing_first":
            first_moment.pop("output_projection.weight")
        elif failure == "second_dtype":
            second_moment["output_projection.weight"] = np.zeros((2, 2), dtype=np.float64)
        elif failure == "second_shape":
            second_moment["output_projection.weight"] = np.zeros((1, 4), dtype=np.float32)
        else:
            second_moment["output_projection.weight"] = -np.ones((2, 2), dtype=np.float32)
        malformed_state = replace(
            state,
            payload=AdamW32Payload(first_moment=first_moment, second_moment=second_moment),
        )
        # When: moment state is preflighted before arithmetic
        # Then: the named invariant refuses before any mutation
        _assert_apply_refuses_without_mutation(
            parameters=parameters,
            gradients=gradients,
            state=malformed_state,
            match=match,
        )
