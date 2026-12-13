"""Given/When/Then contracts for atomic python_jax optimizer neuron reset."""

from dataclasses import dataclass, replace
from functools import partial

import pytest
from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_canonical.optimizer.ports import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
)
from kamerton_python_test_support.reset_evidence import (
    assert_repeatable_reset,
    parameter_storage_identities,
    repeat_reset_invocation,
    reset_test_ports,
)

from kamerton_jax.configuration import (
    ConfigurationRecord,
    ParameterShapePlan,
)
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerResetPorts,
    OptimizerState,
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStateTensor,
    create_state,
    reset_state,
)
from kamerton_jax.optimizer.ports import (
    OptimizerParameterSnapshot,
    OptimizerParameterSource,
)
from kamerton_jax.optimizer.reset_program_ports import (
    OptimizerResetProgramIdentity,
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetCohortProductsRequest,
    ResetParameterRequest,
)
from optimizer.reset.optimizer_reset_test_support import (
    ACTION_IDENTITY,
    FixedResetOperations,
    ledger_for,
    reset_material_provider,
    reset_request,
)
from optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
    tensor_bits,
)


def _current(
    configuration: ConfigurationRecord,
    source: OptimizerParameterSource,
) -> OptimizerStateAndLedger:
    return OptimizerStateAndLedger(
        optimizer_state=create_state(configuration, source, FixedDeviceOperations()),
        neuron_reset_generation_ledger=ledger_for(configuration),
    )


def _state_tensors(state: OptimizerState) -> tuple[OptimizerStateTensor, ...]:
    tensors: list[OptimizerStateTensor] = []
    for parameter in state.parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is Binary32MomentState:
                tensors.append(moment.values)
            else:
                assert type(moment) is BlockwiseQ8MomentState
                tensors.extend((moment.moment_code, moment.moment_scale))
    tensors.extend((state.cohort_ages.first_beta_product, state.cohort_ages.second_beta_product))
    return tuple(tensors)


def _state_snapshot(state: OptimizerState) -> tuple[tuple[object, tuple[int, ...]], ...]:
    return tuple(
        (tensor.tensor_view.descriptor.storage_identity, tensor_bits(tensor))
        for tensor in _state_tensors(state)
    )


class WhenAdamW32ResetAuthorityIsComplete:
    def should_publish_matching_state_and_evidence_when_all_programs_complete(self) -> None:
        # Given: one authenticated generation, reset ledger, and selected block neuron
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        device = FixedResetOperations()

        # When: reset authenticates all authority and completes its closed programs
        result = reset_state(
            configuration,
            source,
            current,
            reset_request(
                configuration,
                source.generation_id,
                current.neuron_reset_generation_ledger,
            ),
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=device,
            ),
        )

        # Then: generation, state, ledger, event, and host receipt metadata publish together
        generation = result.parameters.parameter_generation_id
        assert generation != source.generation_id
        assert result.state_and_ledger.optimizer_state.parameter_generation_id == generation
        assert result.event.post_parameter_generation_id == generation
        assert result.event.pre_parameter_generation_id == source.generation_id
        assert result.event.action_identity_sha256 == ACTION_IDENTITY
        assert result.event_payload and len(result.event_sha256) == 64
        assert result.neuron_reset_generation_ledger_payload
        assert len(result.neuron_reset_generation_ledger_sha256) == 64
        assert result.state_and_ledger.optimizer_state.cohort_ages.update_count == (
            current.optimizer_state.cohort_ages.update_count
        )
        assert device.events[:3] == ["upload"] * 3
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
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )

        # When: independent private executions consume the same request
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

        # Then: evidence is deterministic while candidate device storage remains fresh
        assert_repeatable_reset(results, parameter_storage_identities)


class WhenHybridResetTouchesMultipleSlices:
    def should_group_q8_blocks_and_cohort_products_when_two_slices_are_selected(self) -> None:
        # Given: two selections whose three block weights use resident q8 moments
        configuration = optimizer_configuration(
            "hybrid_blockwise_adamw8bit",
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
            ),
        )
        source = FixedParameterSource()
        current = _current(configuration, source)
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

        # Then: codebooks precede execution, and each touched q8 block is encoded once
        assert device.events[:8] == ["upload"] * 8
        assert "upload" not in device.events[8:]
        rows = tuple(
            value
            for value in device.program_requests
            if type(value) is ResetBlockwiseQ8MomentsRequest and value.axis == 0
        )
        columns = tuple(
            value
            for value in device.program_requests
            if type(value) is ResetBlockwiseQ8MomentsRequest and value.axis == 1
        )
        assert len(rows) == 2 and len(columns) == 1
        assert all(
            value.program_identity is OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_ROW
            for value in rows
        )
        assert (
            columns[0].program_identity
            is OptimizerResetProgramIdentity.RESET_BLOCKWISE_Q8_MOMENTS_COLUMN
        )
        assert all(value.fixed_indices == (1, 2) for value in rows + columns)
        assert all(value.touched_blocks == (0,) for value in rows)
        assert columns[0].touched_blocks == tuple(range(16))
        products = tuple(
            value for value in device.program_requests if type(value) is ResetCohortProductsRequest
        )
        assert len(products) == 1
        assert len(products[0].cohort_ordinals) == 2
        assert result.state_and_ledger.optimizer_state.optimizer_variant == (
            "hybrid_blockwise_adamw8bit"
        )


@dataclass(slots=True)
class _ChangingParameterSource:
    source: FixedParameterSource
    calls: int = 0

    def snapshot(self, parameter_plan: ParameterShapePlan) -> OptimizerParameterSnapshot:
        self.calls += 1
        captured = self.source.snapshot(parameter_plan)
        return (
            captured
            if self.calls == 1
            else OptimizerParameterSnapshot("43" * 32, captured.bindings)
        )


class _FailingMaterialProvider:
    def materialize_reset_material(
        self,
        _request: OptimizerResetMaterialRequest,
    ) -> OptimizerResetMaterialResult:
        raise RuntimeError("injected reset-material failure")


class WhenOptimizerResetCannotComplete:
    def should_refuse_identity_or_ledger_drift_before_device_admission(self) -> None:
        # Given: valid authority and mutations of every externally retained identity class
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )
        candidates = (
            replace(request, action_identity_sha256="not-a-sha256"),
            replace(request, policy_identity_sha256="not-a-sha256"),
            replace(request, prng_semantics_id="unrecognized_reset_v1"),
            replace(request, initialization_event_identity_sha256="44" * 32),
            replace(request, neuron_reset_generation_ledger_payload=b"foreign-ledger"),
        )
        devices = tuple(FixedResetOperations() for _ in candidates)

        # When: each malformed authority reaches the public reset operation
        for candidate, device in zip(candidates, devices, strict=True):
            with pytest.raises(OptimizerStateError) as captured:
                reset_state(
                    configuration,
                    source,
                    current,
                    candidate,
                    OptimizerResetPorts(
                        initialization_record=initialization_record_for(configuration),
                        reset_material_provider=reset_material_provider(configuration),
                        device_operations=device,
                    ),
                )
            assert captured.value.code is OptimizerStateErrorCode.INVALID_ARTIFACT

        # Then: no malformed authority crosses the upload boundary
        assert all(device.events == [] for device in devices)

    @pytest.mark.parametrize(
        ("device", "expected_code"),
        (
            pytest.param(
                FixedResetOperations(fail_on_upload=3),
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                id="late_upload",
            ),
            pytest.param(
                FixedResetOperations(fail_on_program=5),
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                id="late_program",
            ),
            pytest.param(
                FixedResetOperations(alias_on_program=2),
                OptimizerStateErrorCode.DEVICE_RECEIPT_MISMATCH,
                id="aliased_program_output",
            ),
        ),
    )
    def should_preserve_old_state_and_allow_retry_when_private_work_fails(
        self,
        device: FixedResetOperations,
        expected_code: OptimizerStateErrorCode,
    ) -> None:
        # Given: reusable parameter/state authority and one injected private failure
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        request = reset_request(
            configuration,
            source.generation_id,
            current.neuron_reset_generation_ledger,
        )
        before = _state_snapshot(current.optimizer_state)

        # When: reset fails and the same caller authority is retried
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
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
        retry = reset_state(
            configuration,
            source,
            current,
            request,
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=FixedResetOperations(),
            ),
        )

        # Then: no old bytes/generation changed and retry publishes one new generation
        assert captured.value.code is expected_code
        assert _state_snapshot(current.optimizer_state) == before
        assert retry.parameters.parameter_generation_id != source.generation_id

    def should_refuse_invalid_selection_or_provider_before_upload(self) -> None:
        # Given: a duplicate selection and one material provider that cannot complete
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        current = _current(configuration, source)
        devices = (FixedResetOperations(), FixedResetOperations())

        # When: either complete host-authority path fails
        for request, provider, device in (
            (
                reset_request(
                    configuration,
                    source.generation_id,
                    current.neuron_reset_generation_ledger,
                    ((0, 1), (0, 1)),
                ),
                reset_material_provider(configuration),
                devices[0],
            ),
            (
                reset_request(
                    configuration,
                    source.generation_id,
                    current.neuron_reset_generation_ledger,
                ),
                _FailingMaterialProvider(),
                devices[1],
            ),
        ):
            with pytest.raises(OptimizerStateError):
                reset_state(
                    configuration,
                    source,
                    current,
                    request,
                    OptimizerResetPorts(
                        initialization_record=initialization_record_for(configuration),
                        reset_material_provider=provider,
                        device_operations=device,
                    ),
                )

        # Then: neither unauthenticated transaction reaches a device port
        assert all(device.events == [] for device in devices)

    def should_refuse_source_mutation_after_private_compute(self) -> None:
        # Given: a source that changes generation at final publication preflight
        configuration = optimizer_configuration("adamw32")
        original = FixedParameterSource()
        current = _current(configuration, original)
        source = _ChangingParameterSource(original)
        device = FixedResetOperations()

        # When: complete private computation is followed by source reauthentication
        with pytest.raises(OptimizerStateError) as captured:
            reset_state(
                configuration,
                source,
                current,
                reset_request(
                    configuration,
                    original.generation_id,
                    current.neuron_reset_generation_ledger,
                ),
                OptimizerResetPorts(
                    initialization_record=initialization_record_for(configuration),
                    reset_material_provider=reset_material_provider(configuration),
                    device_operations=device,
                ),
            )

        # Then: no privately completed candidate reaches the caller
        assert captured.value.code is OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED
        assert device.program_requests
