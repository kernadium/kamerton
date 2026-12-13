"""Given/When/Then contracts for atomic python_triton optimizer neuron reset."""

from functools import partial

import pytest
from kamerton_python_test_support.optimizer_inventory import capture_native_port_failure
from kamerton_python_test_support.reset_evidence import (
    assert_repeatable_reset,
    parameter_storage_identities,
    repeat_reset_invocation,
    reset_test_ports,
)

from kamerton_triton.configuration import (
    OptimizerVariant,
)
from kamerton_triton.optimizer.reset import OptimizerResetPorts, reset_state
from kamerton_triton.optimizer.reset_program_ports import (
    OptimizerResetProgramIdentity,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetCohortProductsRequest,
    ResetParameterRequest,
)
from tests.optimizer.persistence.optimizer_persistence_test_support import (
    state_storage_identities,
)
from tests.optimizer.reset.optimizer_reset_test_support import (
    ACTION_IDENTITY,
    FixedResetOperations,
    current_state_and_ledger,
    reset_material_provider,
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
)


class WhenAdamW32ResetAuthorityIsComplete:
    def should_publish_matching_parameter_state_ledger_and_event_when_all_programs_complete(
        self,
    ) -> None:
        # Given: one authenticated generation, reset ledger, and selected block neuron
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )
        device = FixedResetOperations()
        prior_state_identities = state_storage_identities(current.optimizer_state)

        # When: reset authenticates all host authority and completes every device program
        result = reset_state(
            configuration,
            source,
            current,
            request,
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=device,
            ),
        )

        # Then: one matching fresh generation and exact ledger/event evidence publish together
        assert result.parameters.parameter_generation_id != source.generation_id
        assert (
            result.state_and_ledger.optimizer_state.parameter_generation_id
            == result.parameters.parameter_generation_id
            == result.event.post_parameter_generation_id
        )
        assert result.event.pre_parameter_generation_id == source.generation_id
        assert result.event.action_identity_sha256 == ACTION_IDENTITY
        assert result.event_payload
        assert len(result.event_sha256) == 64
        assert result.neuron_reset_generation_ledger_payload
        assert len(result.neuron_reset_generation_ledger_sha256) == 64
        assert (
            result.state_and_ledger.optimizer_state.cohort_ages.update_count
            == current.optimizer_state.cohort_ages.update_count
        )
        assert state_storage_identities(result.state_and_ledger.optimizer_state) != (
            prior_state_identities
        )
        assert device.events[:3] == ["upload", "upload", "upload"]
        assert "upload" not in device.events[3:]
        assert tuple(
            (type(value), value.program_identity) for value in device.program_requests
        ) == (
            (ResetParameterRequest, OptimizerResetProgramIdentity.RESET_PARAMETER_ROW),
            (
                ResetBinary32MomentsRequest,
                OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW,
            ),
            (ResetParameterRequest, OptimizerResetProgramIdentity.RESET_PARAMETER_ROW),
            (
                ResetBinary32MomentsRequest,
                OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_ROW,
            ),
            (ResetParameterRequest, OptimizerResetProgramIdentity.RESET_PARAMETER_COLUMN),
            (
                ResetBinary32MomentsRequest,
                OptimizerResetProgramIdentity.RESET_BINARY32_MOMENTS_COLUMN,
            ),
            (ResetCohortProductsRequest, OptimizerResetProgramIdentity.RESET_COHORT_PRODUCTS),
        )

    def should_derive_identical_evidence_when_same_authority_is_retried(self) -> None:
        # Given: one immutable current reset authority
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )

        # When: independent private executions consume the same reset request
        results = repeat_reset_invocation(
            reset_state,
            (configuration, source, current, request),
            partial(
                reset_test_ports,
                configuration,
                initialization_record_for,
                reset_material_provider,
                FixedResetOperations,
                OptimizerResetPorts,
            ),
        )

        # Then: freshness and evidence bytes are deterministic while device storage stays fresh
        assert_repeatable_reset(results, parameter_storage_identities)


class WhenHybridResetTouchesMultipleSlices:
    def should_group_q8_resets_when_multiple_slices_are_selected(self) -> None:
        # Given: two selected neurons in a graph whose three block weights use q8 moments
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
            ),
        )
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        device = FixedResetOperations()

        # When: both selections are reset in one authenticated transaction
        result = reset_state(
            configuration,
            source,
            current,
            reset_request(
                configuration,
                source.generation_id,
                current.neuron_reset_generation_ledger,
                ((0, 1), (0, 2)),
            ),
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=device,
            ),
        )

        # Then: rows share block zero, columns cover all 16 blocks, and ages reset per cohort
        q8_rows = tuple(
            value
            for value in device.program_requests
            if type(value) is ResetBlockwiseQ8MomentsRequest and value.axis == 0
        )
        q8_columns = tuple(
            value
            for value in device.program_requests
            if type(value) is ResetBlockwiseQ8MomentsRequest and value.axis == 1
        )
        assert len(q8_rows) == 2
        assert len(q8_columns) == 1
        assert all(
            value.program_identity is OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW
            for value in q8_rows
        )
        assert (
            q8_columns[0].program_identity
            is OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_COLUMN
        )
        assert all(value.fixed_indices == (1, 2) for value in q8_rows + q8_columns)
        assert all(value.touched_blocks == (0,) for value in q8_rows)
        assert q8_columns[0].touched_blocks == tuple(range(16))
        assert (
            sum(type(value) is ResetCohortProductsRequest for value in device.program_requests) == 2
        )
        assert result.state_and_ledger.optimizer_state.optimizer_variant is (
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT
        )


class WhenNativeResetPortArgumentsFail:
    @pytest.mark.parametrize(
        "failure_type",
        (pytest.param(TypeError, id="type"), pytest.param(ValueError, id="value")),
    )
    def should_preserve_the_original_native_port_catch_scope(
        self, failure_type: type[Exception], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: fully authenticated native reset authority and a failing upload port.
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        current = current_state_and_ledger(configuration, source)
        request = reset_request(
            configuration, source.generation_id, current.neuron_reset_generation_ledger
        )
        ports = reset_test_ports(
            configuration,
            initialization_record_for,
            reset_material_provider,
            FixedResetOperations,
            OptimizerResetPorts,
        )
        failure = failure_type("injected malformed reset upload argument")
        # When: the existing public reset operation reaches that actual native port.
        refused = capture_native_port_failure(
            lambda: reset_state(configuration, source, current, request, ports),
            (FixedResetOperations, "upload_authenticated_state_view"),
            failure,
            monkeypatch,
            failure_type,
        )
        # Then: Triton propagates the argument failure, never disguising it as a device refusal.
        assert refused is failure
