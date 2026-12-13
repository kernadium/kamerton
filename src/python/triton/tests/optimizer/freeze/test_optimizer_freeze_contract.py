"""Host contracts for explicit, request-local whole-cohort freeze authority."""

from typing import cast

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    FreezeSelection,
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
    ExecutedOptimizerProgramReceipt,
    OptimizerProgramRequest,
    _complete_optimizer_program,
)
from tests.optimizer.persistence.optimizer_persistence_test_support import ledger_for, state_bits
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedGradientSource,
    FixedOptimizerProgramOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)


class _FrozenCopyPrograms:
    """Exercise publication with exact-copy receipts, without emulating optimizer arithmetic."""

    def execute_optimizer_program(
        self, request: OptimizerProgramRequest
    ) -> ExecutedOptimizerProgramReceipt:
        assert not any(request.cohort_activity.bits)
        source_indices: tuple[int, ...]
        if type(request) is AdvanceCohortProductsRequest:
            source_indices = (0, 1)
        elif type(request) is AdamW32ParameterRequest:
            source_indices = (0, 2, 3)
        else:
            source_indices = (0, 2, 3, 4, 5)
        tensors = tuple(
            torch_backend.logical_tensor(request.input_views[index]).clone()
            for index in source_indices
        )
        views = tuple(torch_backend.admit_contiguous_tensor(tensor) for tensor in tensors)
        return _complete_optimizer_program(request, views, tensors)


class WhenFreezeSelectionCrossesTheOptimizerBoundary:
    @pytest.mark.parametrize(
        "ordinals",
        (
            pytest.param(("-1",), id="negative"),
            pytest.param(("01",), id="leading-zero"),
            pytest.param(("1", "1"), id="duplicate"),
            pytest.param(("2", "1"), id="descending"),
            pytest.param(("11",), id="outside-cohort-count"),
            pytest.param(("\u0661",), id="non-ascii"),
            pytest.param((True,), id="boolean"),
        ),
    )
    def should_refuse_before_sources_or_device_work_when_selection_is_invalid(
        self, ordinals: tuple[object, ...]
    ) -> None:
        # Given: a valid state but an invalid request-local complete-cohort selection
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        source_calls = parameters.calls
        device = FixedOptimizerProgramOperations()
        selection = FreezeSelection(update_cohort_ordinals=cast(tuple[str, ...], ordinals))

        # When: the public apply boundary reauthenticates selection against the target plan
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(
                    parameter_source=parameters,
                    gradient_source=FixedGradientSource(
                        configuration.configuration_sha256, "batch_invalid_freeze"
                    ),
                    optimizer_state=state,
                    freeze_selection=selection,
                ),
                device,
            )

        # Then: refusal leaves both source ownership and the device untouched
        assert captured.value.code is OptimizerStateErrorCode.INVALID_FREEZE_SELECTION
        assert parameters.calls == source_calls
        assert device.requests == []

    def should_bind_activity_and_generation_when_identical_receipts_use_different_selections(
        self,
    ) -> None:
        # Given: one shared transaction and two explicit selections with identical device receipts
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(configuration.configuration_sha256, "batch_freeze_fork")
        selection = FreezeSelection(update_cohort_ordinals=("0", "5", "10"))
        selected_device = FixedOptimizerProgramOperations()

        # When: apply sends request-owned activity to every program and binds its exact authority
        selected = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=selection,
            ),
            selected_device,
        )
        active = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=gradients,
                optimizer_state=state,
                freeze_selection=ALL_COHORTS_ACTIVE,
            ),
            FixedOptimizerProgramOperations(),
        )

        # Then: activity is complete and immutable, and content equality cannot erase selection
        assert all(
            request.cohort_activity.bits == bytes((0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0))
            for request in selected_device.requests
        )
        assert (
            selected.parameters.parameter_generation_id != active.parameters.parameter_generation_id
        )
        assert state_bits(selected.optimizer_state) == state_bits(active.optimizer_state)


class WhenAllFrozenCopyReceiptsAreCommitted:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT, id="hybrid-q8"),
        ),
    )
    def should_increment_only_update_count_and_keep_fresh_authority_when_state_resumes(
        self, variant: OptimizerVariant
    ) -> None:
        # Given: full-sized q8-capable state and exact-copy device receipts for an all-frozen apply
        configuration = optimizer_configuration(
            variant, OptimizerFixtureSettings(input_width=64, model_width=64, intermediate_width=1)
        )
        parameters = FixedParameterSource()
        device = FixedDeviceOperations()
        state = create_state(configuration, parameters, device)
        for view in parameters.views:
            torch_backend.logical_tensor(view).fill_(0.5)
        prior = state_bits(state)
        count = state.cohort_ages.first_beta_product.shape.checked_element_count
        selection = FreezeSelection(
            update_cohort_ordinals=tuple(str(value) for value in range(count))
        )

        # When: native apply adopts complete copy receipts and its state is checkpointed/reloaded
        result = apply_step(
            configuration,
            OptimizerStepRequest(
                parameter_source=parameters,
                gradient_source=FixedGradientSource(
                    configuration.configuration_sha256, "batch_all_frozen"
                ),
                optimizer_state=state,
                freeze_selection=selection,
            ),
            _FrozenCopyPrograms(),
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

        # Then: unchanged parameter/state content retains a new transaction with one root receipt
        assert state_bits(resumed.optimizer_state) == prior == state_bits(state)
        assert resumed.optimizer_state.cohort_ages.update_count == 1
        assert state.cohort_ages.update_count == 0
        assert resumed.optimizer_state.parameter_generation_id == next_source.generation_id
        assert next_source.generation_id != parameters.generation_id
        for before, after in zip(parameters.views, next_source.views, strict=True):
            assert tuple(torch_backend.iter_tensor_payload_bits(before)) == tuple(
                torch_backend.iter_tensor_payload_bits(after)
            )
            assert before.descriptor.storage_identity != after.descriptor.storage_identity
