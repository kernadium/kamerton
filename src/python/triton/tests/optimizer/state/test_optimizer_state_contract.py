"""Given/When/Then contract tests for python_triton optimizer-state construction."""

from dataclasses import replace

import pytest
from kamerton_python_test_support.optimizer_inventory import (
    assert_invalid_direct_receipt_output,
    assert_large_normalization_moments,
    assert_optimizer_variant_contract,
    capture_step_policy_failures,
    incomplete_receipt_read_refusal,
    large_normalization_settings,
    moment_inventory_count_refusal,
)

from kamerton_triton._internal import optimizer_device_adapter
from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton.configuration import OptimizerVariant, plan_parameter_shapes
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStateTensor,
    OptimizerStepRequest,
    apply_step,
    create_state,
    step_validation,
)
from kamerton_triton.optimizer.errors import OptimizerParameterSourceError
from kamerton_triton.optimizer.inventory import build_state_inventory
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.optimizer.state.optimizer_state_test_support import (
    PARAMETER_GENERATION_ID,
    FixedDeviceOperations,
    FixedGradientSource,
    FixedOptimizerProgramOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    graph_only_configuration,
    optimizer_configuration,
    tensor_bits,
)


class WhenTheOptimizerVariantIsObserved:
    def should_use_the_closed_family_optimizer_variant_without_a_fallback(self) -> None:
        # Given: the native facade binds the sole family optimizer identity type.
        # When: shared controls invoke its actual constructor and exhaustive dispatch.
        # Then: native identity, wire values and forged/unknown refusals all hold.
        assert_optimizer_variant_contract(OptimizerVariant)


class WhenStateStorageAdmissionIsIncomplete:
    def should_reject_a_direct_receipt_output_index_at_native_construction(self) -> None:
        # Given: one actual completed native allocation receipt and its valid state tensor.
        state = create_state(
            optimizer_configuration(OptimizerVariant.ADAMW32),
            FixedParameterSource(),
            FixedDeviceOperations(),
        )
        moment = state.parameter_states[0].first_moment
        assert type(moment) is Binary32MomentState
        # When: a new state value declares a nonexistent output of that direct receipt.
        tensor = moment.values
        # Then: native construction refuses precisely and leaves the original receipt intact.
        assert_invalid_direct_receipt_output(tensor, "uniform state receipt has exactly one output")
        assert tensor._output_index == 0

    def should_normalize_an_index_error_from_an_incomplete_native_receipt_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid native state value whose receipt-read seam subsequently fails.
        state = create_state(
            optimizer_configuration(OptimizerVariant.ADAMW32),
            FixedParameterSource(),
            FixedDeviceOperations(),
        )
        moment = state.parameter_states[0].first_moment
        assert type(moment) is Binary32MomentState
        tensor = moment.values

        # When: the actual native storage reader accesses that incomplete receipt.
        refused = incomplete_receipt_read_refusal(
            tensor,
            OptimizerStateTensor,
            monkeypatch,
            step_validation._state_tensor_reader.require_named,
            OptimizerStateError,
        )
        # Then: the native inventory code and the shared exact message/cause checks agree.
        assert refused.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH

    @pytest.mark.parametrize(
        "expected_count",
        (
            pytest.param(0, id="missing-inventory-tensor"),
            pytest.param(2, id="extra-inventory-tensor"),
        ),
    )
    def should_refuse_a_moment_inventory_count_before_pairing_tensor_fields(
        self, expected_count: int
    ) -> None:
        # Given: real binary32 storage and an adjacent malformed private inventory projection.
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())
        inventory = build_state_inventory(
            configuration.model_configuration,
            plan_parameter_shapes(configuration.model_configuration),
            OptimizerVariant.ADAMW32,
        )
        # When: the actual native moment reader sees unequal observed/inventory counts.
        refused = moment_inventory_count_refusal(
            state.parameter_states[0].first_moment,
            inventory.parameter_moments[0].first_moment,
            expected_count,
            step_validation._moment_reader.require,
            OptimizerStateError,
        )
        # Then: count mismatch is typed, never a bare zip(strict=True) ValueError.
        assert refused.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH


class WhenAdamW32StateIsCreated:
    def should_publish_complete_device_backed_state_when_all_receipts_match(self) -> None:
        # Given: a complete parameter generation and a recording device-operation port
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: the optimizer constructs its complete fresh state candidate
        state = create_state(configuration, source, device)

        # Then: every moment is +0, both numeric age vectors are +1, and metadata is zero
        assert state.optimizer_variant is OptimizerVariant.ADAMW32
        assert state.parameter_generation_id == PARAMETER_GENERATION_ID
        assert len(state.parameter_states) == 8
        assert len(device.requests) == 18
        for parameter in state.parameter_states:
            assert isinstance(parameter.first_moment, Binary32MomentState)
            assert isinstance(parameter.second_moment, Binary32MomentState)
            assert set(tensor_bits(parameter.first_moment.values)) == {0x0000_0000}
            assert set(tensor_bits(parameter.second_moment.values)) == {0x0000_0000}
        assert len(tensor_bits(state.cohort_ages.first_beta_product)) == 11
        assert set(tensor_bits(state.cohort_ages.first_beta_product)) == {0x3F80_0000}
        assert set(tensor_bits(state.cohort_ages.second_beta_product)) == {0x3F80_0000}
        assert state.cohort_ages.update_count == 0


class WhenHybridMomentEligibilityIsDerived:
    @pytest.mark.parametrize(
        ("model_width", "input_width", "expected_type", "expected_scale_count"),
        (
            pytest.param(65, 63, Binary32MomentState, None, id="4095_element_matrix"),
            pytest.param(64, 64, BlockwiseQ8MomentState, 16, id="4096_element_matrix"),
            pytest.param(17, 241, BlockwiseQ8MomentState, 17, id="4097_element_matrix"),
        ),
    )
    def should_switch_at_exact_matrix_threshold_when_state_is_created(
        self,
        model_width: int,
        input_width: int,
        expected_type: type[Binary32MomentState] | type[BlockwiseQ8MomentState],
        expected_scale_count: int | None,
    ) -> None:
        # Given: a hybrid configuration whose input matrix straddles the q8 threshold
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                model_width=model_width,
                input_width=input_width,
                intermediate_width=1,
                output_width=1,
            ),
        )

        # When: the complete fresh state inventory is materialized
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())
        first = state.parameter_states[0].first_moment
        second = state.parameter_states[0].second_moment

        # Then: only an eligible matrix uses exact q8 zero codes and tensor-local scales
        assert type(first) is expected_type
        assert type(second) is expected_type
        if type(first) is BlockwiseQ8MomentState and type(second) is BlockwiseQ8MomentState:
            assert set(tensor_bits(first.moment_code)) == {127}
            assert set(tensor_bits(second.moment_code)) == {0}
            assert len(tensor_bits(first.moment_scale)) == expected_scale_count
            assert set(tensor_bits(first.moment_scale)) == {0}
            assert set(tensor_bits(second.moment_scale)) == {0}

    def should_keep_large_rank_one_normalization_moments_in_fp32_when_state_is_created(
        self,
    ) -> None:
        # Given: hybrid state whose normalization scales contain exactly 4096 elements
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            large_normalization_settings(OptimizerFixtureSettings),
        )

        # When: storage eligibility is derived for the complete fresh state
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())

        # Then: both rank-one normalization records stay fp32 despite their element count
        assert_large_normalization_moments(
            (state.parameter_states[1], state.parameter_states[-3]), Binary32MomentState
        )


class WhenStateConstructionCannotComplete:
    def should_preserve_inputs_and_allow_retry_when_a_later_allocation_fails(self) -> None:
        # Given: a source snapshot and an injected failure after two private allocations
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        source = FixedParameterSource()
        source_snapshot = source.snapshot(plan_parameter_shapes(configuration.model_configuration))
        input_identities = tuple(
            binding.tensor_view.descriptor.storage_identity for binding in source_snapshot.bindings
        )
        failing = FixedDeviceOperations(fail_on_call=3)

        # When: construction fails after earlier candidate buffers succeeded
        with pytest.raises(OptimizerStateError) as captured:
            create_state(configuration, source, failing)

        # Then: no state is returned, source storage is unchanged, and a clean retry succeeds
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.requests) == 3
        assert tuple(view.descriptor.storage_identity for view in source.views) == input_identities
        retried = create_state(configuration, source, FixedDeviceOperations())
        assert retried.parameter_generation_id == PARAMETER_GENERATION_ID

    def should_refuse_before_source_observation_when_optimizer_is_absent(self) -> None:
        # Given: a graph-only configuration and otherwise usable state ports
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: optimizer state creation authenticates the configuration
        with pytest.raises(OptimizerStateError) as captured:
            create_state(graph_only_configuration(), source, device)

        # Then: the typed refusal precedes parameter observation and device allocation
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED
        assert source.calls == 0
        assert device.requests == []

    def should_refuse_when_two_state_receipts_alias_one_allocation(self) -> None:
        # Given: a device port that reuses its first same-shaped allocation
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        device = FixedDeviceOperations(alias_second_call=True)

        # When: the host optimizer authenticates the second private receipt
        with pytest.raises(OptimizerStateError) as captured:
            create_state(configuration, FixedParameterSource(), device)

        # Then: no aliased optimizer-state candidate crosses the public operation
        assert captured.value.code is OptimizerStateErrorCode.OUTPUT_ALIASING


class _MovingGenerationRegistry:
    """A registry double whose generation id changes between the two reads of the snapshot."""

    def __init__(self) -> None:
        self._reads = 0

    @property
    def parameter_generation_id(self) -> str:
        self._reads += 1
        return "1" * 64 if self._reads == 1 else "2" * 64


class WhenTheOptimizerSnapshotsTheParameterRegistry:
    def should_refuse_a_plan_that_is_not_exact(self) -> None:
        # Given: a registry source and a plan-shaped value that is not a ParameterShapePlan
        source = ParameterRegistrySource(_MovingGenerationRegistry())  # type: ignore[arg-type]  # negative control: the plan check precedes any registry read

        # When: the optimizer asks for a snapshot
        with pytest.raises(OptimizerParameterSourceError) as refused:
            source.snapshot(())  # type: ignore[arg-type]  # negative control: a tuple is not a plan

        # Then: the plan is refused before the registry is read
        assert str(refused.value) == "parameter plan must be exact"

    def should_refuse_a_generation_that_moves_during_authentication(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a registry whose generation id changes while its views are reauthenticated
        registry = _MovingGenerationRegistry()
        monkeypatch.setattr(
            ParameterRegistrySource,
            "_snapshot_readers",
            replace(
                optimizer_device_adapter._parameter_snapshot_readers,
                authenticate=lambda *_arguments: (),
            ),
        )
        plan = plan_parameter_shapes(admitted_graph_configuration().model_configuration)

        # When: the optimizer asks for a snapshot
        with pytest.raises(OptimizerParameterSourceError) as refused:
            ParameterRegistrySource(registry).snapshot(plan)  # type: ignore[arg-type]  # negative control: a generation double stands for the registry

        # Then: the moved generation is refused instead of binding stale views
        assert str(refused.value) == "parameter generation changed during optimizer authentication"
        assert registry._reads == 2


class WhenNativeStepPoliciesAreCompared:
    def should_preserve_identity_order_and_activity_allocation_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authentic state whose complete compatibility differs at beta_one.
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        foreign_state = replace(
            state,
            identity=replace(
                state.identity, compatibility=replace(state.identity.compatibility, beta_one=0.25)
            ),
        )
        gradients = FixedGradientSource(configuration.configuration_sha256, "policy_control")
        device = FixedOptimizerProgramOperations()
        # When: the actual native entry encounters competing source and identity failures.
        source_failure, activity_failure = capture_step_policy_failures(
            (
                lambda: apply_step(
                    configuration,
                    OptimizerStepRequest(parameters, gradients, foreign_state, ALL_COHORTS_ACTIVE),
                    device,
                ),
                lambda: apply_step(
                    configuration,
                    OptimizerStepRequest(parameters, gradients, state, ALL_COHORTS_ACTIVE),
                    device,
                ),
            ),
            FixedParameterSource,
            monkeypatch,
            OptimizerStateError,
        )
        # Then: the original native order and allocation catch policy remain discriminating.
        assert type(source_failure) is OptimizerStateError
        assert source_failure.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert type(activity_failure) is OptimizerStateError
        assert activity_failure.code is OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE
        assert str(activity_failure) == "optimizer cohort activity cannot be materialized"
        assert type(activity_failure.__cause__) is MemoryError
        assert device.requests == []
