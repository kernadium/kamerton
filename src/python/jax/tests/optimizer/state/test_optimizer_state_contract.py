"""Given/When/Then contract tests for python_jax optimizer-state construction."""

import pytest
from kamerton_python_test_support.optimizer_inventory import (
    assert_invalid_direct_receipt_output,
    assert_large_normalization_moments,
    assert_optimizer_variant_contract,
    incomplete_receipt_read_refusal,
    large_normalization_settings,
    moment_inventory_count_refusal,
)

from kamerton_jax import optimizer
from kamerton_jax.configuration import OptimizerVariant, plan_parameter_shapes
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStateTensor,
    UpdateCohortAgeState,
    create_state,
    dump_state,
    load_state,
    step_validation,
)
from kamerton_jax.optimizer.inventory import build_state_inventory
from kamerton_jax.optimizer.persistence import load_state as owned_load_state
from kamerton_jax.optimizer.persistence_dump import dump_state as owned_dump_state
from kamerton_jax.optimizer.state_factory import (
    _reauthenticate_configuration,
)
from kamerton_jax.optimizer.state_factory import create_state as owned_create_state
from optimizer.state.optimizer_state_test_support import (
    PARAMETER_GENERATION_ID,
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    graph_only_configuration,
    optimizer_configuration,
    tensor_bits,
)


class WhenTheOptimizerFacadeIsObserved:
    def should_snapshot_optimizer_values_without_retaining_the_callers_record(self) -> None:
        # Given: one immutable admitted training configuration and its optimizer.
        configuration = optimizer_configuration("adamw32")
        original = configuration.optimizer_configuration

        # When: the existing create-state reader reparses bytes and takes its required copy.
        admitted, optimizer_values, digest = _reauthenticate_configuration(configuration)

        # Then: identical values and canonical identity do not reuse a caller-owned object.
        assert optimizer_values == original
        assert optimizer_values is not original
        assert optimizer_values is not admitted.optimizer_configuration
        assert len(digest) == 64

    def should_use_the_closed_family_optimizer_variant_without_a_fallback(self) -> None:
        # Given: the native facade binds the sole family optimizer identity type.
        # When: shared controls invoke its actual constructor and exhaustive dispatch.
        # Then: native identity, wire values and forged/unknown refusals all hold.
        assert_optimizer_variant_contract(OptimizerVariant)

    def should_expose_the_owned_create_state_operation_when_imported(self) -> None:
        # Given: the first three JAX optim operations and their immutable result/refusal types
        expected_names = (
            "Binary32MomentState",
            "BlockwiseQ8MomentState",
            "OptimizerMomentState",
            "OptimizerParameterMomentState",
            "OptimizerResetPorts",
            "OptimizerResetRequest",
            "OptimizerResetResult",
            "OptimizerState",
            "OptimizerStateAndLedger",
            "OptimizerStateDump",
            "OptimizerStateError",
            "OptimizerStateErrorCode",
            "OptimizerStateTensor",
            "OptimizerStepRequest",
            "OptimizerStepResult",
            "UpdateCohortAgeState",
            "apply_step",
            "create_state",
            "dump_state",
            "load_state",
            "reset_state",
        )

        # When: the public optimizer facade is inspected
        observed_names = tuple(optimizer.__all__)

        # Then: all four real owned operations are exposed without a framework optimizer
        assert observed_names == expected_names
        assert create_state is owned_create_state
        assert dump_state is owned_dump_state
        assert load_state is owned_load_state


class WhenStateStorageAdmissionIsIncomplete:
    def should_reject_a_direct_receipt_output_index_at_native_construction(self) -> None:
        # Given: one actual completed native allocation receipt and its valid state tensor.
        state = create_state(
            optimizer_configuration("adamw32"), FixedParameterSource(), FixedDeviceOperations()
        )
        moment = state.parameter_states[0].first_moment
        assert type(moment) is Binary32MomentState
        # When: a new state value declares a nonexistent output of that direct receipt.
        tensor = moment.values
        # Then: native construction refuses precisely and leaves the original receipt intact.
        assert_invalid_direct_receipt_output(tensor, "direct state receipt has exactly one output")
        assert tensor._output_index == 0

    def should_normalize_an_index_error_from_an_incomplete_native_receipt_read(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a valid native state value whose receipt-read seam subsequently fails.
        state = create_state(
            optimizer_configuration("adamw32"), FixedParameterSource(), FixedDeviceOperations()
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
        configuration = optimizer_configuration("adamw32")
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())
        inventory = build_state_inventory(
            configuration.model_configuration,
            plan_parameter_shapes(configuration.model_configuration),
            "adamw32",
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
    def should_publish_complete_resident_state_when_all_receipts_match(self) -> None:
        # Given: a complete parameter generation and recording device port
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: optim constructs every private state tensor before publication
        state = create_state(configuration, source, device)

        # Then: moments are +0, numeric ages are +1, and host receipt metadata is exact u64 zero
        assert state.optimizer_variant is OptimizerVariant.ADAMW32
        assert state.parameter_generation_id == PARAMETER_GENERATION_ID
        assert len(state.parameter_states) == 8
        assert len(device.requests) == 18
        for parameter in state.parameter_states:
            assert type(parameter.first_moment) is Binary32MomentState
            assert type(parameter.second_moment) is Binary32MomentState
            assert set(tensor_bits(parameter.first_moment.values)) == {0x0000_0000}
            assert set(tensor_bits(parameter.second_moment.values)) == {0x0000_0000}
        first_product = state.cohort_ages.first_beta_product
        second_product = state.cohort_ages.second_beta_product
        assert len(tensor_bits(first_product)) == 11
        assert set(tensor_bits(first_product)) == {0x3F80_0000}
        assert set(tensor_bits(second_product)) == {0x3F80_0000}
        assert type(state.cohort_ages.update_count) is int
        assert state.cohort_ages.update_count == 0

    @pytest.mark.parametrize(
        "update_count",
        (
            pytest.param(-1, id="negative"),
            pytest.param(1 << 64, id="above_uint64"),
            pytest.param(False, id="boolean"),
        ),
    )
    def should_refuse_non_uint64_receipt_metadata_when_an_age_is_constructed(
        self,
        update_count: int,
    ) -> None:
        # Given: valid resident bias-correction products from a complete state
        state = create_state(
            optimizer_configuration("adamw32"),
            FixedParameterSource(),
            FixedDeviceOperations(),
        )
        ages = state.cohort_ages

        # When: the age constructor observes non-uint64 receipt metadata
        with pytest.raises(TypeError, match="exact unsigned-64") as captured:
            UpdateCohortAgeState(
                ages.first_beta_product,
                ages.second_beta_product,
                update_count,
            )

        # Then: the host-owned boundary refuses it without JAX conversion
        assert str(captured.value) == "optimizer update_count must be an exact unsigned-64 integer"

    def should_preserve_the_maximum_uint64_receipt_when_an_age_is_constructed(self) -> None:
        # Given: valid resident products and the maximal admitted host receipt value
        state = create_state(
            optimizer_configuration("adamw32"),
            FixedParameterSource(),
            FixedDeviceOperations(),
        )
        ages = state.cohort_ages

        # When: the exact metadata carrier is constructed
        maximum = UpdateCohortAgeState(
            ages.first_beta_product,
            ages.second_beta_product,
            (1 << 64) - 1,
        )

        # Then: no JAX dtype conversion or signed truncation changes its value
        assert type(maximum.update_count) is int
        assert maximum.update_count == (1 << 64) - 1


class WhenHybridMomentEligibilityIsDerived:
    @pytest.mark.parametrize(
        ("model_width", "input_width", "expected_type", "expected_scale_count"),
        (
            pytest.param(65, 63, Binary32MomentState, None, id="4095_element_matrix"),
            pytest.param(64, 64, BlockwiseQ8MomentState, 16, id="4096_element_matrix"),
            pytest.param(17, 241, BlockwiseQ8MomentState, 17, id="4097_partial_block_matrix"),
        ),
    )
    def should_switch_at_the_exact_matrix_threshold_when_state_is_created(
        self,
        model_width: int,
        input_width: int,
        expected_type: type[Binary32MomentState] | type[BlockwiseQ8MomentState],
        expected_scale_count: int | None,
    ) -> None:
        # Given: an input matrix whose extent straddles the operative q8 threshold
        configuration = optimizer_configuration(
            "hybrid_blockwise_adamw8bit",
            OptimizerFixtureSettings(
                model_width=model_width,
                input_width=input_width,
                intermediate_width=1,
                output_width=1,
            ),
        )

        # When: the complete current-contract inventory is materialized
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())
        first = state.parameter_states[0].first_moment
        second = state.parameter_states[0].second_moment

        # Then: only eligible matrices use exact current codes and one scale per 256 values
        assert type(first) is expected_type
        assert type(second) is expected_type
        if type(first) is BlockwiseQ8MomentState and type(second) is BlockwiseQ8MomentState:
            assert set(tensor_bits(first.moment_code)) == {127}
            assert set(tensor_bits(second.moment_code)) == {0}
            assert len(tensor_bits(first.moment_scale)) == expected_scale_count
            assert set(tensor_bits(first.moment_scale)) == {0}
            assert set(tensor_bits(second.moment_scale)) == {0}

    def should_keep_large_rank_one_moments_in_fp32_when_extent_reaches_threshold(self) -> None:
        # Given: normalization vectors with exactly 4096 elements in hybrid state
        configuration = optimizer_configuration(
            "hybrid_blockwise_adamw8bit",
            large_normalization_settings(OptimizerFixtureSettings),
        )

        # When: representation eligibility is derived from role as well as extent
        state = create_state(configuration, FixedParameterSource(), FixedDeviceOperations())

        # Then: both rank-one normalization records remain direct fp32 moments
        assert_large_normalization_moments(
            (state.parameter_states[1], state.parameter_states[-3]), Binary32MomentState
        )


class WhenStateConstructionCannotComplete:
    def should_preserve_inputs_and_allow_retry_when_a_late_allocation_fails(self) -> None:
        # Given: source storage and an injected failure after two private allocations
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        plan = plan_parameter_shapes(configuration.model_configuration)
        source.snapshot(plan)
        input_identities = tuple(view.descriptor.storage_identity for view in source.views)
        failing = FixedDeviceOperations(fail_on_call=3)

        # When: one later state allocation refuses
        with pytest.raises(OptimizerStateError) as captured:
            create_state(configuration, source, failing)

        # Then: no result published, parameters retain identity, and the same authority retries
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(failing.requests) == 3
        assert tuple(view.descriptor.storage_identity for view in source.views) == input_identities
        retried = create_state(configuration, source, FixedDeviceOperations())
        assert retried.parameter_generation_id == PARAMETER_GENERATION_ID

    def should_refuse_before_source_observation_when_optimizer_is_absent(self) -> None:
        # Given: a graph-only configuration and otherwise usable ports
        source = FixedParameterSource()
        device = FixedDeviceOperations()

        # When: create_state authenticates the complete configuration
        with pytest.raises(OptimizerStateError) as captured:
            create_state(graph_only_configuration(), source, device)

        # Then: the typed refusal precedes parameter observation or allocation
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_NOT_CONFIGURED
        assert source.calls == 0
        assert device.requests == []

    def should_refuse_when_two_state_receipts_alias_one_allocation(self) -> None:
        # Given: a port that reuses its first allocation for the second request
        device = FixedDeviceOperations(alias_second_call=True)

        # When: the host optimizer authenticates the second private receipt
        with pytest.raises(OptimizerStateError) as captured:
            create_state(optimizer_configuration("adamw32"), FixedParameterSource(), device)

        # Then: no aliased state candidate crosses the operation boundary
        assert captured.value.code is OptimizerStateErrorCode.OUTPUT_ALIASING

    def should_refuse_before_allocation_when_parameter_inventory_is_incomplete(self) -> None:
        # Given: a source that omits the final configured graph parameter
        source = FixedParameterSource(omit_last=True)
        device = FixedDeviceOperations()

        # When: create_state authenticates the complete inventory
        with pytest.raises(OptimizerStateError) as captured:
            create_state(optimizer_configuration("adamw32"), source, device)

        # Then: no device state allocation begins for the incomplete registry
        assert captured.value.code is OptimizerStateErrorCode.PARAMETER_PLAN_MISMATCH
        assert device.requests == []

    @pytest.mark.parametrize(
        "generation_id",
        (
            pytest.param("17" * 31, id="short_sha256"),
            pytest.param("AB" * 32, id="uppercase_sha256"),
        ),
    )
    def should_refuse_before_allocation_when_parameter_generation_is_invalid(
        self,
        generation_id: str,
    ) -> None:
        # Given: a complete source whose claimed generation is not lowercase SHA-256
        source = FixedParameterSource(generation_id=generation_id)
        device = FixedDeviceOperations()

        # When: create_state authenticates the generation join
        with pytest.raises(OptimizerStateError) as captured:
            create_state(optimizer_configuration("adamw32"), source, device)

        # Then: no numerical state allocation occurs under the invalid identity
        assert captured.value.code is OptimizerStateErrorCode.INVALID_PARAMETER_GENERATION
        assert device.requests == []
