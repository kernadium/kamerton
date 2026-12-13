"""Hybrid Blockwise AdamW8bit state and update-flow known-answer tests."""

from collections.abc import Mapping
from math import prod

import numpy as np
from numpy.typing import NDArray

from kamerton_canonical.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
)
from kamerton_canonical.engine import (
    GradientRegistry,
    ParameterSpec,
    parameter_fingerprint,
    parameter_specs,
)
from kamerton_canonical.optimizer.cohorts import ALL_COHORTS_ACTIVE
from kamerton_canonical.optimizer.state_persistence.codec import (
    BlockwiseMomentEncoding,
    decode_moment,
    encode_first_moment,
    encode_second_moment,
    is_q8_eligible,
)
from kamerton_canonical.optimizer.update.core import (
    AdamW32Payload,
    HybridBlockwiseAdamW8bitPayload,
    OptimizerState,
    OptimizerStepRequest,
)
from kamerton_canonical.optimizer.update.transaction_generation import OptimizerOnlyContext
from kamerton_canonical.runner.optimizer_composition.optimizer_composition import (
    apply_step,
    create_state,
)
from tests.optimizer_update.optimizer_update_test_support import hybrid_graph, hybrid_optimizer

type FloatTensor = NDArray[np.float32]
type Registry = dict[str, FloatTensor]
type StoredMoment = FloatTensor | BlockwiseMomentEncoding

_ELIGIBLE_MATRIX_COUNT = 5
_SCALES_PER_ELIGIBLE_MATRIX = 16


def _graph_configuration() -> ModelConfiguration:
    return hybrid_graph()


def _optimizer_configuration(variant: OptimizerVariant) -> OptimizerConfiguration:
    return hybrid_optimizer(variant)


def _parameter_registry(graph: ModelConfiguration) -> Registry:
    return {
        spec.name: np.full(spec.shape, 0.25, dtype=np.float32) for spec in parameter_specs(graph)
    }


def _gradient_registry(graph: ModelConfiguration) -> Registry:
    gradients: Registry = {}
    for spec_number, spec in enumerate(parameter_specs(graph)):
        ordinal = np.arange(prod(spec.shape), dtype=np.float32).reshape(spec.shape)
        gradients[spec.name] = (
            np.remainder(ordinal + np.float32(spec_number), np.float32(31.0)) - np.float32(15.0)
        ) / np.float32(16.0)
    return gradients


def _stored_value(mapping: Mapping[str, StoredMoment], spec: ParameterSpec) -> StoredMoment:
    return mapping[spec.name]


def _decoded_mapping(
    graph: ModelConfiguration, mapping: Mapping[str, StoredMoment]
) -> dict[str, FloatTensor]:
    return {
        spec.name: (
            decode_moment(value)
            if type(value := _stored_value(mapping, spec)) is BlockwiseMomentEncoding
            else value
        )
        for spec in parameter_specs(graph)
    }


def _assert_encoding_equal(observed: StoredMoment, expected: BlockwiseMomentEncoding) -> None:
    assert type(observed) is BlockwiseMomentEncoding
    assert observed.kind == expected.kind
    np.testing.assert_array_equal(observed.moment_code, expected.moment_code)
    np.testing.assert_array_equal(observed.moment_scale, expected.moment_scale)


def _require_encoding(value: StoredMoment) -> BlockwiseMomentEncoding:
    assert type(value) is BlockwiseMomentEncoding
    return value


def _assert_hybrid_storage_matches_adam_moments(
    *,
    graph: ModelConfiguration,
    hybrid: HybridBlockwiseAdamW8bitPayload,
    adam: AdamW32Payload,
) -> None:
    for spec in parameter_specs(graph):
        observed_first = _stored_value(hybrid.first_moment, spec)
        observed_second = _stored_value(hybrid.second_moment, spec)
        if is_q8_eligible(spec):
            _assert_encoding_equal(
                observed_first, encode_first_moment(adam.first_moment[spec.name])
            )
            _assert_encoding_equal(
                observed_second, encode_second_moment(adam.second_moment[spec.name])
            )
        else:
            assert type(observed_first) is np.ndarray
            assert type(observed_second) is np.ndarray
            np.testing.assert_array_equal(observed_first, adam.first_moment[spec.name])
            np.testing.assert_array_equal(observed_second, adam.second_moment[spec.name])


class WhenFreshHybridStateIsCreated:
    def should_store_only_eligible_matrices_as_canonical_q8(self) -> None:
        # Given: every canonical matrix role has exactly 4096 elements
        graph = _graph_configuration()
        parameters = _parameter_registry(graph)

        # When: fresh Hybrid state is created
        state = create_state(
            graph_configuration=graph,
            optimizer_configuration=_optimizer_configuration("hybrid_blockwise_adamw8bit"),
            parameter_registry=parameters,
        )

        # Then: five matrix roles use fresh q8 while every 1-D role remains fp32
        assert type(state.payload) is HybridBlockwiseAdamW8bitPayload
        eligible_count = 0
        for spec in parameter_specs(graph):
            first = _stored_value(state.payload.first_moment, spec)
            second = _stored_value(state.payload.second_moment, spec)
            if is_q8_eligible(spec):
                eligible_count += 1
                assert type(first) is BlockwiseMomentEncoding
                assert type(second) is BlockwiseMomentEncoding
                assert first.kind == "signed_first_moment"
                assert second.kind == "unsigned_second_moment"
                assert first.moment_code.shape == spec.shape
                assert second.moment_code.shape == spec.shape
                np.testing.assert_array_equal(
                    first.moment_code, np.full(spec.shape, 127, dtype=np.uint8)
                )
                np.testing.assert_array_equal(
                    second.moment_code, np.zeros(spec.shape, dtype=np.uint8)
                )
                assert first.moment_scale.shape == (_SCALES_PER_ELIGIBLE_MATRIX,)
                assert second.moment_scale.shape == (_SCALES_PER_ELIGIBLE_MATRIX,)
                assert first.moment_scale.view(np.uint32).tolist() == [0] * 16
                assert second.moment_scale.view(np.uint32).tolist() == [0] * 16
            else:
                assert type(first) is np.ndarray
                assert type(second) is np.ndarray
                np.testing.assert_array_equal(first, np.zeros(spec.shape, dtype=np.float32))
                np.testing.assert_array_equal(second, np.zeros(spec.shape, dtype=np.float32))
        assert eligible_count == _ELIGIBLE_MATRIX_COUNT


class WhenFreshAdamW32AndHybridTakeTheirFirstStep:
    def should_publish_identical_parameters_before_storage_loss_can_feed_back(self) -> None:
        # Given: identical parameters, gradients, ages, and fresh logical zero moments
        graph = _graph_configuration()
        parameters = _parameter_registry(graph)
        gradients = _gradient_registry(graph)
        adam_configuration = _optimizer_configuration("adamw32")
        hybrid_configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        adam_state = create_state(
            graph_configuration=graph,
            optimizer_configuration=adam_configuration,
            parameter_registry=parameters,
        )
        hybrid_state = create_state(
            graph_configuration=graph,
            optimizer_configuration=hybrid_configuration,
            parameter_registry=parameters,
        )

        # When: each variant applies the same first update
        assert adam_state.parameter_generation_id == hybrid_state.parameter_generation_id
        bound_gradients = GradientRegistry(
            entries=gradients, source_parameter_generation_id=adam_state.parameter_generation_id
        )
        adam_result = apply_step(
            graph_configuration=graph,
            optimizer_configuration=adam_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=bound_gradients,
                optimizer_state=adam_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        hybrid_result = apply_step(
            graph_configuration=graph,
            optimizer_configuration=hybrid_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=bound_gradients,
                optimizer_state=hybrid_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )

        # Then: current parameters are exact AdamW32 results; only next-step storage is quantized
        for spec in parameter_specs(graph):
            np.testing.assert_array_equal(
                hybrid_result.parameter_registry[spec.name],
                adam_result.parameter_registry[spec.name],
            )
        np.testing.assert_array_equal(
            hybrid_result.optimizer_state.cohort_ages.first_beta_product,
            adam_result.optimizer_state.cohort_ages.first_beta_product,
        )
        np.testing.assert_array_equal(
            hybrid_result.optimizer_state.cohort_ages.second_beta_product,
            adam_result.optimizer_state.cohort_ages.second_beta_product,
        )
        assert type(hybrid_result.optimizer_state.payload) is HybridBlockwiseAdamW8bitPayload
        assert type(adam_result.optimizer_state.payload) is AdamW32Payload
        _assert_hybrid_storage_matches_adam_moments(
            graph=graph,
            hybrid=hybrid_result.optimizer_state.payload,
            adam=adam_result.optimizer_state.payload,
        )
        assert any(
            not np.array_equal(
                decode_moment(
                    _require_encoding(
                        _stored_value(hybrid_result.optimizer_state.payload.first_moment, spec)
                    )
                ),
                adam_result.optimizer_state.payload.first_moment[spec.name],
            )
            for spec in parameter_specs(graph)
            if is_q8_eligible(spec)
        )


class WhenAStoredHybridStateTakesItsNextStep:
    def should_decode_old_state_update_logically_then_encode_only_the_next_state(self) -> None:
        # Given: one lossy stored Hybrid state and an AdamW32 bridge over its decoded moments
        graph = _graph_configuration()
        parameters = _parameter_registry(graph)
        gradients = _gradient_registry(graph)
        hybrid_configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
        first = apply_step(
            graph_configuration=graph,
            optimizer_configuration=hybrid_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=parameters,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=parameter_fingerprint(parameters),
                ),
                optimizer_state=create_state(
                    graph_configuration=graph,
                    optimizer_configuration=hybrid_configuration,
                    parameter_registry=parameters,
                ),
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        assert type(first.optimizer_state.payload) is HybridBlockwiseAdamW8bitPayload
        bridge_state = OptimizerState(
            optimizer_variant="adamw32",
            payload=AdamW32Payload(
                first_moment=_decoded_mapping(graph, first.optimizer_state.payload.first_moment),
                second_moment=_decoded_mapping(graph, first.optimizer_state.payload.second_moment),
            ),
            cohort_ages=first.optimizer_state.cohort_ages,
            parameter_generation_id=first.optimizer_state.parameter_generation_id,
        )

        # When: Hybrid and the decoded-state AdamW32 bridge apply the same second update
        hybrid_second = apply_step(
            graph_configuration=graph,
            optimizer_configuration=hybrid_configuration,
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=first.parameter_registry,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=(first.optimizer_state.parameter_generation_id),
                ),
                optimizer_state=first.optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )
        bridge_second = apply_step(
            graph_configuration=graph,
            optimizer_configuration=_optimizer_configuration("adamw32"),
            request=OptimizerStepRequest(
                phase_context=OptimizerOnlyContext(),
                parameter_registry=first.parameter_registry,
                gradient_registry=GradientRegistry(
                    entries=gradients,
                    source_parameter_generation_id=bridge_state.parameter_generation_id,
                ),
                optimizer_state=bridge_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
        )

        # Then: parameters use decoded old state and unquantized new moments before storage encode
        for spec in parameter_specs(graph):
            np.testing.assert_array_equal(
                hybrid_second.parameter_registry[spec.name],
                bridge_second.parameter_registry[spec.name],
            )
        assert type(hybrid_second.optimizer_state.payload) is HybridBlockwiseAdamW8bitPayload
        assert type(bridge_second.optimizer_state.payload) is AdamW32Payload
        _assert_hybrid_storage_matches_adam_moments(
            graph=graph,
            hybrid=hybrid_second.optimizer_state.payload,
            adam=bridge_second.optimizer_state.payload,
        )
