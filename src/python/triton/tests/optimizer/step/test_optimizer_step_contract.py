"""Given/When/Then host contracts for atomic python_triton optimizer apply composition."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from kamerton_canonical.data_type import DataTypeError, require_tensor

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.data_type import NormalizedLayoutTransform
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    apply_step,
    create_state,
    dump_state,
    load_state,
)
from kamerton_triton.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    HybridBlockwiseParameterRequest,
)
from tests.optimizer.persistence.optimizer_persistence_test_support import (
    _state_identities,
    ledger_for,
    state_bits,
)
from tests.optimizer.state.optimizer_state_test_support import (
    PARAMETER_GENERATION_ID,
    FixedDeviceOperations,
    FixedGradientSource,
    FixedOptimizerProgramOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.optimizer.step import test_optimizer_step_triton as existing_optimizer


class WhenIndependentOptimizerReferencesReadNativeTensors:
    def should_own_c_order_numpy_storage_without_changing_any_fp32_word(self) -> None:
        # Given: transposed CPU Torch storage with signed zero, a subnormal and exact edge words
        words = (0x00000001, 0x80000000, 0x3F800001, 0xBF800001, 0x00800000, 0x7F7FFFFF)
        source = (
            torch.tensor(words, dtype=torch.uint32)
            .view(torch.float32)
            .reshape(2, 3)
            .transpose(0, 1)
        )
        view = torch_backend.admit_tensor(source, NormalizedLayoutTransform((1, 0), (1, 1)))
        with pytest.raises(DataTypeError, match="unsupported terminal owner"):
            require_tensor(source.numpy(), np.float32, (3, 2), "borrowed Torch reference")

        # When: the existing physical-test readback helper explicitly copies into owned NumPy
        owned = existing_optimizer._array(view)

        # Then: exact logical words survive, canonical admission accepts, and no alias remains
        assert owned.flags.owndata and owned.flags.c_contiguous and owned.base is None
        assert require_tensor(owned, np.float32, (3, 2), "owned reference") is owned
        expected = np.asarray(words, dtype=np.uint32).reshape(2, 3).transpose()
        np.testing.assert_array_equal(owned.view(np.uint32), expected)
        source.zero_()
        np.testing.assert_array_equal(owned.view(np.uint32), expected)


class WhenAdamW32IsAppliedToAnAuthenticatedGeneration:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid-q8"),
        ),
    )
    def should_preserve_fresh_generation_on_resume_when_parameter_bytes_are_identical(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: exact parameter bytes also returned by the structural program port
        configuration = optimizer_configuration(variant)
        parameters = FixedParameterSource()
        device = FixedDeviceOperations()
        state = create_state(configuration, parameters, device)
        for view in parameters.views:
            torch_backend.logical_tensor(view).fill_(0.5)
        prior_bits = tuple(
            tuple(torch_backend.iter_tensor_payload_bits(view)) for view in parameters.views
        )
        prior_generation = parameters.generation_id

        # When: a byte-identical successful transaction is checkpointed and resumed
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=FixedGradientSource(
                    configuration.configuration_sha256, "batch_identical_parameters"
                ),
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            FixedOptimizerProgramOperations(),
        )
        next_source = FixedParameterSource(
            generation_id=result.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in result.parameters.bindings),
        )
        checkpoint = dump_state(
            configuration,
            next_source,
            OptimizerStateAndLedger(
                optimizer_state=result.optimizer_state,
                neuron_reset_generation_ledger=ledger_for(configuration),
            ),
            device,
        )
        resumed = load_state(
            configuration, next_source, checkpoint.payloads, checkpoint.descriptor_identity, device
        )

        # Then: content equality never collapses transaction freshness or retained persistence
        assert (
            tuple(tuple(torch_backend.iter_tensor_payload_bits(view)) for view in next_source.views)
            == prior_bits
        )
        assert next_source.generation_id != prior_generation
        assert resumed.optimizer_state.parameter_generation_id == next_source.generation_id
        assert resumed.optimizer_state.cohort_ages.update_count == 1
        assert state_bits(resumed.optimizer_state) == state_bits(result.optimizer_state)
        assert parameters.generation_id == prior_generation
        assert (
            dump_state(configuration, next_source, resumed, device).payloads == checkpoint.payloads
        )

    def should_publish_complete_fresh_parameters_state_and_transaction_identity(self) -> None:
        # Given: complete parameters, matching gradients, and fresh resident AdamW32 state
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(
            configuration.configuration_sha256,
            "batch_optimizer_contract",
        )
        device = FixedOptimizerProgramOperations()
        original_parameter_identities = tuple(
            view.descriptor.storage_identity for view in parameters.views
        )
        original_state_identities = _state_identities(state)

        # When: all cohort ages and every parameter transition complete privately
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            device,
        )

        # Then: one new matching generation is published without aliasing either input generation
        assert type(device.requests[0]) is AdvanceCohortProductsRequest
        assert all(type(request) is AdamW32ParameterRequest for request in device.requests[1:])
        assert len(device.requests) == len(state.parameter_states) + 1
        assert result.parameters.parameter_generation_id != PARAMETER_GENERATION_ID
        assert (
            result.optimizer_state.parameter_generation_id
            == result.parameters.parameter_generation_id
        )
        assert result.optimizer_state.cohort_ages.update_count == 1
        assert tuple(view.descriptor.storage_identity for view in parameters.views) == (
            original_parameter_identities
        )
        assert _state_identities(state) == original_state_identities
        published_identities = {
            binding.tensor_view.descriptor.storage_identity
            for binding in result.parameters.bindings
        }
        assert published_identities.isdisjoint(original_parameter_identities)
        assert published_identities.isdisjoint(original_state_identities)

    def should_bind_exact_all_active_cohorts_and_exclude_bias_from_weight_decay(self) -> None:
        # Given: the non-square one-block graph and its complete matching optimizer inputs
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        device = FixedOptimizerProgramOperations()

        # When: apply derives element-to-cohort addressing from canonical parameter roles
        apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=FixedGradientSource(
                    configuration.configuration_sha256, "batch_cohort_mapping"
                ),
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            device,
        )

        # Then: rows/columns use their OPT-AGE-001 formulas and only output bias omits decay
        requests = tuple(
            request for request in device.requests[1:] if type(request) is AdamW32ParameterRequest
        )
        addresses = tuple(
            (
                request.scalars.cohort_base,
                request.scalars.cohort_divisor,
                request.scalars.cohort_modulus,
                request.scalars.cohort_by_modulus,
            )
            for request in requests
        )
        assert addresses == (
            (0, 2, 1, False),
            (2, 1, 1, False),
            (4, 2, 1, False),
            (4, 2, 1, False),
            (4, 1, 3, True),
            (7, 1, 1, False),
            (9, 2, 1, False),
            (9, 1, 1, False),
        )
        assert tuple(request.scalars.apply_weight_decay for request in requests) == (
            True,
            True,
            True,
            True,
            True,
            True,
            True,
            False,
        )


class WhenHybridBlockwiseAdamWIsApplied:
    def should_use_q8_programs_only_for_the_exact_eligible_matrix_inventory(self) -> None:
        # Given: a hybrid graph whose five matrix parameters meet the 4096-element threshold
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
            ),
        )
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        device = FixedOptimizerProgramOperations()

        # When: one all-active hybrid transition is assembled
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=FixedGradientSource(
                    configuration.configuration_sha256, "batch_hybrid_inventory"
                ),
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            device,
        )

        # Then: exactly matrix-eligible states retain q8 codes/scales and all others remain fp32
        assert (
            sum(type(request) is HybridBlockwiseParameterRequest for request in device.requests)
            == 5
        )
        assert sum(type(request) is AdamW32ParameterRequest for request in device.requests) == 3
        assert tuple(
            type(parameter.first_moment) for parameter in result.optimizer_state.parameter_states
        ) == (
            BlockwiseQ8MomentState,
            Binary32MomentState,
            BlockwiseQ8MomentState,
            BlockwiseQ8MomentState,
            BlockwiseQ8MomentState,
            Binary32MomentState,
            BlockwiseQ8MomentState,
            Binary32MomentState,
        )


class WhenOptimizerApplyCannotComplete:
    def should_preserve_inputs_and_allow_retry_when_a_later_program_fails(self) -> None:
        # Given: a valid state transaction and failure after products plus one parameter complete
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(configuration.configuration_sha256, "batch_retry")
        input_identities = (
            tuple(view.descriptor.storage_identity for view in parameters.views),
            _state_identities(state),
        )
        failing = FixedOptimizerProgramOperations(fail_on_call=3)

        # When: a later program refuses and the caller retries from the original authorities
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=gradients,
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                failing,
            )
        retry = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            FixedOptimizerProgramOperations(),
        )

        # Then: no input changed, the refusal is typed, and the clean retry publishes once
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert (
            tuple(view.descriptor.storage_identity for view in parameters.views)
            == input_identities[0]
        )
        assert _state_identities(state) == input_identities[1]
        assert retry.optimizer_state.cohort_ages.update_count == 1

    def should_refuse_overflow_and_scope_mismatch_before_any_device_program(self) -> None:
        # Given: one update_count at uint64 maximum and one foreign batch/config gradient scope
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        overflow = replace(
            state,
            cohort_ages=replace(state.cohort_ages, update_count=(1 << 64) - 1),
        )
        device = FixedOptimizerProgramOperations()

        # When: preflight authenticates overflow and a mismatched configuration digest
        with pytest.raises(OptimizerStateError) as overflow_failure:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=FixedGradientSource(
                        configuration.configuration_sha256, "batch_overflow"
                    ),
                    optimizer_state=overflow,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                device,
            )
        with pytest.raises(OptimizerStateError) as scope_failure:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=FixedGradientSource("0" * 64, "batch_foreign"),
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                device,
            )

        # Then: neither malformed transaction allocates or launches a device candidate
        assert overflow_failure.value.code is OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW
        assert scope_failure.value.code is OptimizerStateErrorCode.GRADIENT_SCOPE_MISMATCH
        assert device.requests == []

    def should_fork_generation_when_authenticated_batch_identity_differs(self) -> None:
        # Given: one checkpoint and two distinct caller-authenticated input-plus-target identities
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())

        # When: independent branches apply the same numerical buffers under different batches
        generations = tuple(
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=FixedGradientSource(
                        configuration.configuration_sha256, batch_identity
                    ),
                    optimizer_state=state,
                    freeze_selection=ALL_COHORTS_ACTIVE,
                ),
                FixedOptimizerProgramOperations(),
            ).parameters.parameter_generation_id
            for batch_identity in ("batch_branch_input_target_a", "batch_branch_input_target_b")
        )

        # Then: the engine-owned freshness identifier distinguishes the consumed transaction
        assert generations[0] != generations[1]
