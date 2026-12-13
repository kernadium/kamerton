"""Physical frozen-cohort, whole-block storage, and retained-age continuation proofs."""

from collections.abc import Mapping

import numpy as np
import pytest
from kamerton_canonical.optimizer.update.core import OptimizerStepResult as CanonicalStepResult

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import TorchOptimizerDeviceOperations
from kamerton_triton._internal.optimizer_step_adapter import TorchOptimizerStepDeviceOperations
from kamerton_triton.configuration import AdmittedConfiguration, OptimizerVariant
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    FreezeSelection,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from tests.optimizer.persistence.optimizer_persistence_test_support import state_bits
from tests.optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.optimizer.step import test_optimizer_step_triton as existing_steps
from tests.random_number_generation.parameter_initialization_test_support import require_gpu_anchor

pytestmark = pytest.mark.rocm


def _canonical_resume_after_freeze(
    configuration: AdmittedConfiguration,
    parameters: Mapping[str, existing_steps.FloatArray],
    gradients: Mapping[str, existing_steps.FloatArray],
    frozen: FreezeSelection,
) -> CanonicalStepResult:
    warm = existing_steps._canonical_step(configuration, parameters, gradients)
    paused = existing_steps._canonical_step(
        configuration,
        warm.parameter_registry,
        gradients,
        warm.optimizer_state,
        freeze_selection=frozen,
    )
    return existing_steps._canonical_step(
        configuration, paused.parameter_registry, gradients, paused.optimizer_state
    )


class WhenFrozenCohortsRunOnTheSelectedGpu:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid-q8"),
        ),
    )
    def should_preserve_all_payloads_and_resume_retained_age_when_every_cohort_is_frozen(
        self, variant: OptimizerVariant
    ) -> None:
        # Given: nonzero resident moment history in both fp32 and q8-capable parameter storage
        configuration = optimizer_configuration(
            variant,
            OptimizerFixtureSettings(input_width=65, model_width=64, intermediate_width=65),
        )
        source, gradients, host_parameters, host_gradients = existing_steps._source_mappings(
            configuration, require_gpu_anchor(), hybrid_pattern=True
        )
        state = create_state(configuration, source, TorchOptimizerDeviceOperations())
        operations = TorchOptimizerStepDeviceOperations()
        warm = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=source,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            operations,
        )
        source = FixedParameterSource(
            generation_id=warm.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in warm.parameters.bindings),
        )
        gradients.source_generation_id = source.generation_id
        baseline = state_bits(warm.optimizer_state)
        count = warm.optimizer_state.cohort_ages.first_beta_product.shape.checked_element_count
        frozen = FreezeSelection(update_cohort_ordinals=tuple(str(value) for value in range(count)))

        # When: an all-frozen transaction succeeds and its next request explicitly unfreezes
        paused = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=source,
                gradient_source=gradients,
                optimizer_state=warm.optimizer_state,
                freeze_selection=frozen,
            ),
            operations,
        )
        resumed_source = FixedParameterSource(
            generation_id=paused.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in paused.parameters.bindings),
        )
        gradients.source_generation_id = resumed_source.generation_id
        resumed = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=resumed_source,
                gradient_source=gradients,
                optimizer_state=paused.optimizer_state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            operations,
        )
        expected = _canonical_resume_after_freeze(
            configuration, host_parameters, host_gradients, frozen
        )

        # Then: all-frozen bytes and products stay exact; only root count and freshness advance
        assert state_bits(paused.optimizer_state) == baseline
        assert paused.optimizer_state.cohort_ages.update_count == 2
        assert paused.parameters.parameter_generation_id != source.generation_id
        for before, after in zip(source.views, resumed_source.views, strict=True):
            assert tuple(torch_backend.iter_tensor_payload_bits(before)) == tuple(
                torch_backend.iter_tensor_payload_bits(after)
            )
        existing_steps._assert_state_matches_canonical(
            resumed.optimizer_state, expected.optimizer_state
        )
        for name, actual in existing_steps._mapping(resumed).items():
            np.testing.assert_array_equal(actual, expected.parameter_registry[name])

    def should_reencode_mixed_blocks_and_copy_frozen_blocks_when_cohort_rows_and_columns_overlap(
        self,
    ) -> None:
        # Given: four 65-wide frozen input rows and an intermediate row/column in q8 mixed blocks
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(input_width=65, model_width=64, intermediate_width=65),
        )
        source, gradients, host_parameters, host_gradients = existing_steps._source_mappings(
            configuration, require_gpu_anchor(), hybrid_pattern=True
        )
        state = create_state(configuration, source, TorchOptimizerDeviceOperations())
        selection = FreezeSelection(update_cohort_ordinals=("0", "1", "2", "3", "129"))
        warm = apply_step(
            configuration,
            OptimizerStepRequest(source, gradients, state, ALL_COHORTS_ACTIVE),
            TorchOptimizerStepDeviceOperations(),
        )
        source = FixedParameterSource(
            generation_id=warm.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in warm.parameters.bindings),
        )
        gradients.source_generation_id = source.generation_id
        expected_warm = existing_steps._canonical_step(
            configuration, host_parameters, host_gradients
        )

        # When: one request applies active cohorts and commits complete affected codec blocks
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=source,
                gradient_source=gradients,
                optimizer_state=warm.optimizer_state,
                freeze_selection=selection,
            ),
            TorchOptimizerStepDeviceOperations(),
        )
        expected = existing_steps._canonical_step(
            configuration,
            expected_warm.parameter_registry,
            host_gradients,
            expected_warm.optimizer_state,
            freeze_selection=selection,
        )

        # Then: the existing independent codec/update oracle covers frozen, mixed, and tail blocks
        existing_steps._assert_state_matches_canonical(
            result.optimizer_state, expected.optimizer_state
        )
        for name, actual in existing_steps._mapping(result).items():
            np.testing.assert_array_equal(actual, expected.parameter_registry[name])
