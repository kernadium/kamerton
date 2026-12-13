"""Given/When/Then contracts for one all-active python_jax optimizer apply."""

import hashlib
from dataclasses import replace

import pytest
from kamerton_python_shared.optimizer.state.custody import CohortActivity
from kamerton_python_test_support.optimizer_inventory import (
    MixedMomentRefusalOperations,
    capture_mixed_moment_refusals,
    capture_step_policy_failures,
)

from kamerton_jax._internal import optimizer_step_adapter
from kamerton_jax.configuration import plan_parameter_shapes, serialize_configuration
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerMomentState,
    OptimizerState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStateTensor,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from kamerton_jax.optimizer.errors import OptimizerDeviceOperationError
from kamerton_jax.optimizer.freeze import ALL_COHORTS_ACTIVE
from kamerton_jax.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
)
from kamerton_jax.optimizer.state import _OPTIMIZER_STATE_TYPES, state_tensor_views
from kamerton_jax.optimizer.step import _parameter_request
from kamerton_jax.optimizer.step_validation import authenticate_step
from optimizer.state.optimizer_state_test_support import (
    PARAMETER_GENERATION_ID,
    FixedDeviceOperations,
    FixedGradientSource,
    FixedParameterSource,
    FixedStepDeviceOperations,
    OptimizerFixtureSettings,
    optimizer_configuration,
    tensor_bits,
)

_POST_APPLY_GENERATION_DOMAIN = b"kamerton:python_jax:optimizer-apply-generation:v1\x00"


class WhenProgramActivityIsReauthenticated:
    def should_refuse_forged_activity_before_reading_native_input_storage(self) -> None:
        # Given: a constructor-authenticated native product request whose activity is then forged.
        configuration = optimizer_configuration("adamw32")
        source = FixedParameterSource()
        view = (
            source.snapshot(plan_parameter_shapes(configuration.model_configuration))
            .bindings[0]
            .tensor_view
        )
        request = AdvanceCohortProductsRequest(
            first_beta_product=view,
            second_beta_product=view,
            beta_one=0.875,
            beta_two=0.9990234375,
            cohort_activity=CohortActivity(b"\x01" * view.descriptor.storage_extent_elements),
        )
        object.__setattr__(
            request, "cohort_activity", (True,) * view.descriptor.storage_extent_elements
        )

        # When: the existing private adapter authenticates the actual stored activity again.
        with pytest.raises(OptimizerDeviceOperationError) as refused:
            optimizer_step_adapter._authenticate_inputs(request)

        # Then: bool bits never reach native device admission despite a valid original constructor.
        assert str(refused.value) == (
            "optimizer cohort activity differs from its authenticated signature"
        )


def _expected_generation(
    configuration_sha256: str,
    batch_identity: str,
    update_count: int,
) -> str:
    digest = hashlib.sha256(_POST_APPLY_GENERATION_DOMAIN)
    for value in (
        PARAMETER_GENERATION_ID,
        configuration_sha256,
        batch_identity,
        PARAMETER_GENERATION_ID,
        PARAMETER_GENERATION_ID,
    ):
        payload = value.encode("ascii")
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    digest.update(update_count.to_bytes(8, "big"))
    freeze = b'{"frozen_cohort_ordinals":[]}'
    digest.update(len(freeze).to_bytes(8, "big"))
    digest.update(freeze)
    return digest.hexdigest()


def _moment_tensors(moment: OptimizerMomentState) -> tuple[OptimizerStateTensor, ...]:
    if type(moment) is Binary32MomentState:
        return (moment.values,)
    assert type(moment) is BlockwiseQ8MomentState
    return moment.moment_code, moment.moment_scale


def _state_snapshot(state: OptimizerState) -> tuple[tuple[object, tuple[int, ...]], ...]:
    views = state_tensor_views(state)
    owned = [
        tensor
        for parameter in state.parameter_states
        for moment in (parameter.first_moment, parameter.second_moment)
        for tensor in _moment_tensors(moment)
    ]
    owned.extend(
        (
            state.cohort_ages.first_beta_product,
            state.cohort_ages.second_beta_product,
        )
    )
    return tuple(
        (view.descriptor.storage_identity, tensor_bits(tensor))
        for view, tensor in zip(views, owned, strict=True)
    )


class WhenAnAllActiveAdamW32StepIsApplied:
    def should_bind_every_parameter_role_and_publish_one_matching_generation(self) -> None:
        # Given: complete parameter, gradient, and fresh optimizer generations
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(configuration)
        device = FixedStepDeviceOperations()

        # When: the host optimizer executes every statically named resident update
        result = apply_step(
            configuration, OptimizerStepRequest(parameters, gradients, state), device
        )

        # Then: OPT-AGE-001 role addressing and decay are derived with explicit all-active selection
        assert type(device.requests[0]) is AdvanceCohortProductsRequest
        requests = device.requests[1:]
        assert all(type(request) is AdamW32ParameterRequest for request in requests)
        addresses = tuple(
            (
                request.scalars.cohort_base,
                request.scalars.cohort_divisor,
                request.scalars.cohort_modulus,
                request.scalars.cohort_by_modulus,
            )
            for request in requests
            if type(request) is AdamW32ParameterRequest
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
        assert tuple(
            request.scalars.apply_weight_decay
            for request in requests
            if type(request) is AdamW32ParameterRequest
        ) == (True, True, True, True, True, True, True, False)
        payload = serialize_configuration(configuration)
        configuration_sha256 = hashlib.sha256(payload).hexdigest()
        expected_generation = _expected_generation(
            configuration_sha256,
            gradients.batch_identity,
            1,
        )
        assert result.parameters.parameter_generation_id == expected_generation
        assert result.optimizer_state.parameter_generation_id == expected_generation
        assert result.optimizer_state.cohort_ages.update_count == 1

    def should_fork_generation_when_the_authenticated_batch_identity_changes(self) -> None:
        # Given: one fixed generation, state, and two distinct gradient transactions
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())

        # When: otherwise equal candidates consume different authenticated batches
        first = apply_step(
            configuration,
            OptimizerStepRequest(
                parameters, FixedGradientSource(configuration, batch_identity="batch_a"), state
            ),
            FixedStepDeviceOperations(),
        )
        second = apply_step(
            configuration,
            OptimizerStepRequest(
                parameters, FixedGradientSource(configuration, batch_identity="batch_b"), state
            ),
            FixedStepDeviceOperations(),
        )

        # Then: the transaction identities cannot collide despite equal output values
        assert first.parameters.parameter_generation_id != second.parameters.parameter_generation_id


class WhenAnOptimizerStepCannotComplete:
    def should_refuse_mismatched_gradient_scope_before_any_device_program(self) -> None:
        # Given: valid tensors whose gradient record names another configuration
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(configuration, configuration_sha256="23" * 32)
        device = FixedStepDeviceOperations()

        # When: complete preflight authenticates the gradient transaction
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(configuration, OptimizerStepRequest(parameters, gradients, state), device)

        # Then: a typed refusal precedes every candidate launch
        assert captured.value.code is OptimizerStateErrorCode.GRADIENT_SCOPE_MISMATCH
        assert device.requests == []

    def should_refuse_uint64_overflow_before_any_device_program(self) -> None:
        # Given: an otherwise valid state at the final host receipt value
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        maximum = replace(
            state,
            cohort_ages=replace(state.cohort_ages, update_count=(1 << 64) - 1),
        )
        device = FixedStepDeviceOperations()

        # When: apply would increment the root receipt beyond uint64
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(parameters, FixedGradientSource(configuration), maximum),
                device,
            )

        # Then: no JAX integer conversion or device work occurs
        assert captured.value.code is OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW
        assert device.requests == []

    def should_preserve_live_bytes_and_allow_retry_when_the_last_program_fails(self) -> None:
        # Given: authenticated live storage and failure after earlier private outputs exist
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        gradients = FixedGradientSource(configuration)
        plan = plan_parameter_shapes(configuration.model_configuration)
        parameter_identities = tuple(view.descriptor.storage_identity for view in parameters.views)
        state_before = _state_snapshot(state)
        failing = FixedStepDeviceOperations(fail_on_call=len(plan) + 1)

        # When: the final parameter update refuses and the same authority retries
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(configuration, OptimizerStepRequest(parameters, gradients, state), failing)
        retried = apply_step(
            configuration,
            OptimizerStepRequest(parameters, gradients, state),
            FixedStepDeviceOperations(),
        )

        # Then: failure did not mutate inputs or adopt an incomplete generation
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert tuple(view.descriptor.storage_identity for view in parameters.views) == (
            parameter_identities
        )
        assert _state_snapshot(state) == state_before
        assert retried.optimizer_state.cohort_ages.update_count == 1

    def should_refuse_an_output_that_aliases_live_numeric_storage(self) -> None:
        # Given: a forged adapter receipt reusing the first product input
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())

        # When: the candidate receipt is authenticated before publication
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(parameters, FixedGradientSource(configuration), state),
                FixedStepDeviceOperations(alias_output_on_call=1),
            )

        # Then: the complete operation refuses the aliased candidate
        assert captured.value.code is OptimizerStateErrorCode.OUTPUT_ALIASING


class WhenNativeStepPoliciesAreCompared:
    def should_preserve_identity_order_and_activity_allocation_refusal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authentic state whose complete compatibility differs at beta_one.
        configuration = optimizer_configuration("adamw32")
        parameters = FixedParameterSource()
        state = create_state(configuration, parameters, FixedDeviceOperations())
        foreign_state = replace(
            state,
            identity=replace(
                state.identity, compatibility=replace(state.identity.compatibility, beta_one=0.25)
            ),
        )
        gradients = FixedGradientSource(configuration)
        device = FixedStepDeviceOperations()
        # When: the actual native entry encounters competing source and identity failures.
        source_failure, activity_failure = capture_step_policy_failures(
            (
                lambda: apply_step(
                    configuration,
                    OptimizerStepRequest(parameters, gradients, foreign_state),
                    device,
                ),
                lambda: apply_step(
                    configuration, OptimizerStepRequest(parameters, gradients, state), device
                ),
            ),
            FixedParameterSource,
            monkeypatch,
            OptimizerStateError,
        )
        # Then: native source order remains; allocation exhaustion is a typed refusal, not a crash.
        assert type(source_failure) is OptimizerStateError
        assert source_failure.code is OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED
        assert type(activity_failure) is OptimizerStateError
        assert activity_failure.code is OptimizerStateErrorCode.EXTENT_UNREPRESENTABLE
        assert str(activity_failure) == "optimizer cohort activity cannot be materialized"
        assert type(activity_failure.__cause__) is MemoryError
        assert device.requests == []


class WhenStepMomentRepresentationsDisagree:
    def should_refuse_mixed_moment_pairs_with_exact_messages_when_building_requests(self) -> None:
        # Given: authenticated binary32 and blockwise q8 states from real optimizer construction.
        settings = OptimizerFixtureSettings(
            input_width=64, model_width=64, intermediate_width=64, output_width=64
        )
        hybrid_configuration = optimizer_configuration("hybrid_blockwise_adamw8bit", settings)
        hybrid_state = create_state(
            hybrid_configuration, FixedParameterSource(), FixedDeviceOperations()
        )
        q8_moment = hybrid_state.parameter_states[0].first_moment
        assert type(q8_moment) is BlockwiseQ8MomentState
        adamw_configuration = optimizer_configuration("adamw32")
        adamw_parameters = FixedParameterSource()
        adamw_state = create_state(adamw_configuration, adamw_parameters, FixedDeviceOperations())
        authenticated = authenticate_step(
            adamw_configuration,
            adamw_parameters,
            FixedGradientSource(adamw_configuration),
            adamw_state,
            ALL_COHORTS_ACTIVE,
        )
        products = (
            authenticated.state.cohort_ages.first_beta_product.tensor_view,
            authenticated.state.cohort_ages.second_beta_product.tensor_view,
        )

        # When: step request construction and next-moment projection observe mixed pairs.
        refusals = capture_mixed_moment_refusals(
            authenticated,
            authenticated.state.parameter_states[0],
            q8_moment,
            MixedMomentRefusalOperations(
                with_first_parameter=lambda step, first_parameter: replace(
                    step,
                    state=replace(
                        step.state,
                        parameter_states=(first_parameter, *step.state.parameter_states[1:]),
                    ),
                ),
                build_request=lambda step: _parameter_request(step, 0, products),
                execute_request=FixedStepDeviceOperations()._execute_host_program,
                project_moments=_OPTIMIZER_STATE_TYPES.next_moments,
                error_type=OptimizerStateError,
            ),
        )

        # Then: each mismatch raises its exact literal JAX refusal message.
        assert refusals.binary32.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert str(refusals.binary32) == "binary32 program requires two binary32 moments"
        assert refusals.hybrid.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert str(refusals.hybrid) == "hybrid program requires two blockwise q8 moments"
        assert refusals.next_moment.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        assert (
            str(refusals.next_moment) == "optimizer moment pair changed representation during apply"
        )
