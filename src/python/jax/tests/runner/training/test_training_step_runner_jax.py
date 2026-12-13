"""Physical composition proofs for one complete native python_jax training step."""

from typing import Never, cast

import jax
import numpy as np
import pytest
from engine.graph_test_support import graph_input, graph_target, require_rocm_anchor
from optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    initialize_optimizer_for_test,
    optimizer_configuration,
)
from optimizer.step.optimizer_step_jax_test_support import array

from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import GradientRegistry, backward, forward
from kamerton_jax.optimizer import OptimizerState, OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.optimizer.freeze import FreezeSelection
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner import (
    TrainingStepRequest,
    TrainingStepResult,
    compose_training_step,
)
from kamerton_jax.runner.training import training_step as training_step_module
from kamerton_jax.runner.training.optimizer_state import compose_optimizer_state


def _configuration() -> ConfigurationRecord:
    return optimizer_configuration(
        "adamw32",
        OptimizerFixtureSettings(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            block_count=2,
            output_width=2,
            output_bias=True,
            learning_rate=0.125,
            beta_one=0.5,
            beta_two=0.25,
            optimizer_epsilon=0.125,
            weight_decay=0.25,
        ),
    )


def _source_views(
    request: TrainingStepRequest,
) -> tuple[TensorView, ...]:
    return (
        *(entry.tensor_view for entry in request.parameters),
        *state_tensor_views(request.optimizer_state),
        request.input_tensor,
        request.target,
    )


def _snapshots(views: tuple[TensorView, ...]) -> tuple[tuple[object, bytes], ...]:
    return tuple(
        (view.descriptor.storage_identity, array(view).tobytes(order="C")) for view in views
    )


def _request() -> TrainingStepRequest:
    configuration = _configuration()
    anchor = require_rocm_anchor()
    parameters = initialize_optimizer_for_test(configuration, anchor)
    return TrainingStepRequest(
        configuration=configuration,
        parameters=parameters,
        optimizer_state=compose_optimizer_state(configuration, parameters),
        input_tensor=graph_input(anchor),
        target=graph_target("mean_squared_error", anchor),
        batch_identity="jax_native_training_input_and_target",
    )


def _other_target(anchor: TensorView) -> TensorView:
    return jax_backend.admit_host_array_on_device(
        np.asarray(((-1.25, 0.75), (0.125, -0.875)), dtype=np.float32),
        anchor,
    )


class WhenANativeTrainingRequestIsForeign:
    def should_refuse_before_graph_execution_when_the_request_type_is_not_exact(self) -> None:
        # Given: an object outside the native runner representation
        foreign = cast(TrainingStepRequest, object())

        # When: the object reaches the native composition boundary
        with pytest.raises(TypeError) as captured:
            compose_training_step(foreign)

        # Then: no permissive mapping or wire interpretation is attempted
        assert str(captured.value) == "compose_training_step requires an exact native request"


@pytest.mark.rocm
class WhenOneNativeTrainingStepIsComposed:
    def should_refuse_a_cross_fork_registry_even_when_generation_and_label_match(self) -> None:
        # Given: distinct deterministic parameter owners with equal metadata and different targets
        configuration = _configuration()
        anchor = require_rocm_anchor()
        parameters_a = initialize_optimizer_for_test(configuration, anchor)
        parameters_b = initialize_optimizer_for_test(configuration, anchor)
        assert parameters_a is not parameters_b
        assert parameters_a.parameter_generation_id == parameters_b.parameter_generation_id
        forward_a = forward(
            configuration,
            parameters_a,
            graph_input(anchor),
            batch_identity="reusable_batch_label",
        )

        # When: fork B tries to consume fork A's retained forward authority
        with pytest.raises(kernels.KernelError) as captured:
            backward(configuration, parameters_b, forward_a, _other_target(anchor))

        # Then: object ownership, not equal metadata, rejects substitution without consuming A
        assert captured.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE
        rightful = backward(
            configuration,
            parameters_a,
            forward_a,
            graph_target("mean_squared_error", anchor),
        )
        assert rightful.gradient_registry.batch_identity == "reusable_batch_label"

    def should_refuse_cross_fork_parameter_and_state_pairing_with_equal_labels(self) -> None:
        # Given: two lawful branches from the same exact source and reusable metadata label
        request_a = _request()
        request_a = TrainingStepRequest(
            configuration=request_a.configuration,
            parameters=request_a.parameters,
            optimizer_state=request_a.optimizer_state,
            input_tensor=request_a.input_tensor,
            target=request_a.target,
            batch_identity="reusable_training_label",
        )
        request_b = TrainingStepRequest(
            configuration=request_a.configuration,
            parameters=request_a.parameters,
            optimizer_state=request_a.optimizer_state,
            input_tensor=request_a.input_tensor,
            target=_other_target(request_a.input_tensor),
            batch_identity=request_a.batch_identity,
        )
        branch_a = compose_training_step(request_a)
        branch_b = compose_training_step(request_b)
        assert branch_a.parameters is not branch_b.parameters
        assert branch_a.optimizer_state is not branch_b.optimizer_state
        assert (
            branch_a.parameters.parameter_generation_id
            == branch_b.parameters.parameter_generation_id
        )

        # When: a later request combines independently published branch owners
        mixed = TrainingStepRequest(
            configuration=request_a.configuration,
            parameters=branch_a.parameters,
            optimizer_state=branch_b.optimizer_state,
            input_tensor=request_a.input_tensor,
            target=request_a.target,
            batch_identity=request_a.batch_identity,
        )
        with pytest.raises(OptimizerStateError) as captured:
            compose_training_step(mixed)

        # Then: matching strings cannot authorize cross-adoption of the retained state object
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH

    def should_publish_only_a_complete_fresh_generation_without_payload_readback(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one initialized graph, resident optimizer state, and input-target transaction
        request = _request()
        borrowed = _source_views(request)
        before = _snapshots(borrowed)
        source_generation = request.parameters.parameter_generation_id
        expected_backward_status = (len(request.parameters) + 2,)
        observed: list[tuple[tuple[int, ...], str]] = []
        original_device_get = jax.device_get

        def observe_status(value: jax.Array) -> object:
            shape = tuple(value.shape)
            dtype = str(value.dtype)
            observed.append((shape, dtype))
            if dtype != "bool" or shape not in ((), expected_backward_status):
                raise AssertionError("ordinary training must not offload tensor payloads")
            return original_device_get(value)

        # When: all three phases complete with payload host readback forbidden
        with monkeypatch.context() as context:
            context.setattr(jax, "device_get", observe_status)
            result = compose_training_step(request)

        first_result_views = (
            *(entry.tensor_view for entry in result.parameters),
            *state_tensor_views(result.optimizer_state),
        )
        first_result_before = _snapshots(first_result_views)
        first_result_generation = result.parameters.parameter_generation_id
        continuation = compose_training_step(
            TrainingStepRequest(
                configuration=request.configuration,
                parameters=result.parameters,
                optimizer_state=result.optimizer_state,
                input_tensor=request.input_tensor,
                target=request.target,
                batch_identity=request.batch_identity,
            )
        )

        # Then: only one complete fresh generation escapes and caller storage remains unchanged
        assert type(result) is TrainingStepResult
        assert result.output.descriptor.shape_dimensions == (2, 2)
        assert result.loss.descriptor.shape_dimensions == ()
        assert result.input_gradient.descriptor.shape_dimensions == (2, 3)
        assert result.gradient_registry.batch_identity == request.batch_identity
        assert result.gradient_registry.source_parameter_generation_id == source_generation
        assert result.parameters.parameter_generation_id != source_generation
        assert (
            result.parameters.parameter_generation_id
            == result.optimizer_state.parameter_generation_id
        )
        assert result.optimizer_state.cohort_ages.update_count == 1
        assert not hasattr(result, "activation_cache")
        assert ((), "bool") in observed
        assert observed.count((expected_backward_status, "bool")) == 1
        assert all(
            dtype == "bool" and shape in ((), expected_backward_status) for shape, dtype in observed
        )
        assert _snapshots(borrowed) == before
        assert continuation.optimizer_state.cohort_ages.update_count == 2
        assert (
            continuation.parameters.parameter_generation_id
            == continuation.optimizer_state.parameter_generation_id
        )
        assert continuation.parameters.parameter_generation_id != first_result_generation
        assert result.parameters.parameter_generation_id == first_result_generation
        assert result.optimizer_state.cohort_ages.update_count == 1
        assert _snapshots(first_result_views) == first_result_before
        assert not hasattr(continuation, "activation_cache")

    def should_preserve_caller_storage_and_allow_retry_when_late_apply_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: caller-owned generations and a failure injected only after real graph backward
        request = _request()
        borrowed = _source_views(request)
        before = _snapshots(borrowed)
        parameter_generation = request.parameters.parameter_generation_id
        state_generation = request.optimizer_state.parameter_generation_id
        captured_gradients: list[GradientRegistry] = []
        captured_selections: list[FreezeSelection] = []

        def fail_after_backward(
            _configuration: ConfigurationRecord,
            _parameters: object,
            gradients: GradientRegistry,
            _state: OptimizerState,
            *,
            freeze_selection: FreezeSelection,
        ) -> Never:
            captured_gradients.append(gradients)
            captured_selections.append(freeze_selection)
            raise OptimizerStateError(
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                "injected late apply failure",
            )

        # When: graph computation succeeds but optimizer composition refuses before publication
        with monkeypatch.context() as context:
            context.setattr(training_step_module, "compose_optimizer_step", fail_after_backward)
            with pytest.raises(OptimizerStateError) as captured:
                compose_training_step(request)
        retry = compose_training_step(request)

        # Then: no partial state was adopted, the transaction reached backward, and retry works
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert len(captured_gradients) == 1
        assert captured_selections == [request.freeze_selection]
        assert captured_gradients[0].batch_identity == request.batch_identity
        assert request.parameters.parameter_generation_id == parameter_generation
        assert request.optimizer_state.parameter_generation_id == state_generation
        assert _snapshots(borrowed) == before
        assert (
            retry.parameters.parameter_generation_id
            == retry.optimizer_state.parameter_generation_id
        )
        assert retry.optimizer_state.cohort_ages.update_count == 1
