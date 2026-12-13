"""Physical native composition proofs for a complete python_triton training step."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Never

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    OptimizerVariant,
)
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import backward, forward, initialize
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerState,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_triton.runner.training import training_step as training_step_module
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from kamerton_triton.runner.training.training_step import (
    TrainingStepRequest,
    TrainingStepResult,
    compose_training_step,
)
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


def _operands(
    configuration: AdmittedConfiguration,
    anchor: TensorView,
) -> tuple[TensorView, TensorView]:
    model = configuration.model_configuration
    device = torch_backend.logical_tensor(anchor).device
    input_tensor = torch.linspace(
        -0.75,
        1.25,
        steps=configuration.require_workload().batch_size * model.input_width,
        dtype=torch.float32,
        device=device,
    ).reshape(configuration.require_workload().batch_size, model.input_width)
    if configuration.require_workload().loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        target = torch.linspace(
            0.625,
            -0.875,
            steps=configuration.require_workload().batch_size * model.output_width,
            dtype=torch.float32,
            device=device,
        ).reshape(configuration.require_workload().batch_size, model.output_width)
    else:
        target = torch.tensor(
            tuple(
                batch_number % model.output_width
                for batch_number in range(configuration.require_workload().batch_size)
            ),
            dtype=torch.uint32,
            device=device,
        )
    views = tuple(
        torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(tensor.dim()))
        for tensor in (input_tensor, target)
    )
    return views[0], views[1]


def _other_target(anchor: TensorView) -> TensorView:
    tensor = torch.tensor(
        ((-1.25, 0.75), (0.125, -0.875)),
        dtype=torch.float32,
        device=torch_backend.logical_tensor(anchor).device,
    )
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _state_views(state: OptimizerState) -> tuple[TensorView, ...]:
    views: list[TensorView] = []
    for parameter in state.parameter_states:
        for moment in (parameter.first_moment, parameter.second_moment):
            if type(moment) is Binary32MomentState:
                views.append(moment.values.tensor_view)
            else:
                assert type(moment) is BlockwiseQ8MomentState
                views.extend((moment.moment_code.tensor_view, moment.moment_scale.tensor_view))
    views.extend(
        (
            state.cohort_ages.first_beta_product.tensor_view,
            state.cohort_ages.second_beta_product.tensor_view,
        )
    )
    return tuple(views)


def _storage_snapshots(views: tuple[TensorView, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(torch_backend.logical_tensor(view).clone() for view in views)


def _assert_storage_unchanged(
    views: tuple[TensorView, ...],
    snapshots: tuple[torch.Tensor, ...],
) -> None:
    assert all(
        torch.equal(torch_backend.logical_tensor(view), snapshot)
        for view, snapshot in zip(views, snapshots, strict=True)
    )


@contextmanager
def _forbid_payload_readback(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    with monkeypatch.context() as context:
        context.setattr(
            torch_backend,
            "iter_tensor_payload_bits",
            lambda *_arguments: (_ for _ in ()).throw(AssertionError("payload host readback")),
        )
        yield


class WhenOneNativeTrainingStepIsComposed:
    def should_refuse_a_cross_fork_registry_even_when_generation_and_label_match(self) -> None:
        # Given: distinct deterministic parameter owners with equal metadata and different targets
        settings = OptimizerFixtureSettings(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            output_width=2,
            output_bias=True,
            batch_size=2,
        )
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32, settings)
        anchor = require_gpu_anchor()
        parameters_a = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        parameters_b = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        assert parameters_a is not parameters_b
        assert parameters_a.parameter_generation_id == parameters_b.parameter_generation_id
        input_view, target = _operands(configuration, anchor)
        forward_a = forward(
            configuration,
            parameters_a,
            input_view,
            batch_identity="reusable_batch_label",
        )

        # When: fork B tries to consume fork A's retained forward authority
        with pytest.raises(KernelError) as captured:
            backward(configuration, parameters_b, forward_a, _other_target(anchor))

        # Then: object ownership, not equal metadata, rejects substitution without consuming A
        assert captured.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        rightful = backward(configuration, parameters_a, forward_a, target)
        assert rightful.gradient_registry.batch_identity == "reusable_batch_label"

    def should_refuse_cross_fork_parameter_and_state_pairing_with_equal_labels(self) -> None:
        # Given: two lawful branches from the same exact source and reusable metadata label
        settings = OptimizerFixtureSettings(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            output_width=2,
            output_bias=True,
            batch_size=2,
        )
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32, settings)
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        input_view, target = _operands(configuration, anchor)
        request_a = TrainingStepRequest(
            configuration=configuration,
            parameters=parameters,
            optimizer_state=state,
            input_tensor=input_view,
            target=target,
            batch_identity="reusable_training_label",
            freeze_selection=ALL_COHORTS_ACTIVE,
        )
        request_b = TrainingStepRequest(
            configuration=configuration,
            parameters=parameters,
            optimizer_state=state,
            input_tensor=input_view,
            target=_other_target(anchor),
            batch_identity=request_a.batch_identity,
            freeze_selection=ALL_COHORTS_ACTIVE,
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
            configuration=configuration,
            parameters=branch_a.parameters,
            optimizer_state=branch_b.optimizer_state,
            input_tensor=input_view,
            target=target,
            batch_identity=request_a.batch_identity,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )
        with pytest.raises(OptimizerStateError) as captured:
            compose_training_step(mixed)

        # Then: matching strings cannot authorize cross-adoption of the retained state object
        assert captured.value.code is OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH

    @pytest.mark.parametrize(
        ("optimizer_variant", "loss_identity", "output_bias"),
        (
            pytest.param(
                OptimizerVariant.ADAMW32,
                LossIdentity.MEAN_SQUARED_ERROR,
                True,
                id="adamw32_mse_bias",
            ),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                LossIdentity.SOFTMAX_CROSS_ENTROPY,
                False,
                id="hybrid_cross_entropy_biasless",
            ),
        ),
    )
    def should_publish_only_a_complete_fresh_generation_without_payload_readback(
        self,
        monkeypatch: pytest.MonkeyPatch,
        optimizer_variant: OptimizerVariant,
        loss_identity: LossIdentity,
        output_bias: bool,
    ) -> None:
        # Given: one initialized graph, resident optimizer state, and an input-target transaction
        settings = OptimizerFixtureSettings(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            output_width=3,
            output_bias=output_bias,
            batch_size=2,
            loss_identity=loss_identity,
        )
        configuration = optimizer_configuration(optimizer_variant, settings)
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        input_view, target_view = _operands(configuration, anchor)
        source_generation = parameters.parameter_generation_id
        source_versions = tuple(
            torch_backend.mutation_version(entry.tensor_view) for entry in parameters
        )

        # When: the native runner completes all three phases with host payload reads forbidden
        with _forbid_payload_readback(monkeypatch):
            result = compose_training_step(
                TrainingStepRequest(
                    configuration=configuration,
                    parameters=parameters,
                    optimizer_state=state,
                    input_tensor=input_view,
                    target=target_view,
                    batch_identity=(
                        f"batch_native_{optimizer_variant.value}_{loss_identity.value}"
                    ),
                    freeze_selection=ALL_COHORTS_ACTIVE,
                )
            )

        # Then: graph outputs and one fresh matching parameter/state generation publish together
        assert type(result) is TrainingStepResult
        assert result.output.descriptor.shape_dimensions == (2, 3)
        assert result.loss.descriptor.shape_dimensions == ()
        assert result.input_gradient.descriptor.shape_dimensions == (2, 3)
        assert result.gradient_registry.source_parameter_generation_id == source_generation
        assert result.parameters.parameter_generation_id != source_generation
        assert (
            result.parameters.parameter_generation_id
            == result.optimizer_state.parameter_generation_id
        )
        assert result.optimizer_state.cohort_ages.update_count == 1
        assert parameters.parameter_generation_id == source_generation
        assert (
            tuple(torch_backend.mutation_version(entry.tensor_view) for entry in parameters)
            == source_versions
        )

    def should_preserve_caller_bytes_and_generations_when_late_apply_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: exact caller-owned generations and a failure injected only after graph backward
        settings = OptimizerFixtureSettings(
            input_width=3,
            model_width=4,
            intermediate_width=5,
            output_width=2,
            output_bias=True,
            batch_size=2,
        )
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32, settings)
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        input_view, target_view = _operands(configuration, anchor)
        borrowed = (
            *(entry.tensor_view for entry in parameters),
            *_state_views(state),
        )
        snapshots = _storage_snapshots(borrowed)
        parameter_generation = parameters.parameter_generation_id
        state_generation = state.parameter_generation_id

        def fail_after_backward(*_arguments: object, **_keywords: object) -> Never:
            raise OptimizerStateError(
                OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
                "injected late apply failure",
            )

        monkeypatch.setattr(training_step_module, "compose_optimizer_step", fail_after_backward)

        # When: graph computation succeeds but optimizer composition refuses before publication
        with (
            _forbid_payload_readback(monkeypatch),
            pytest.raises(OptimizerStateError) as captured,
        ):
            compose_training_step(
                TrainingStepRequest(
                    configuration=configuration,
                    parameters=parameters,
                    optimizer_state=state,
                    input_tensor=input_view,
                    target=target_view,
                    batch_identity="batch_native_late_apply_failure",
                    freeze_selection=ALL_COHORTS_ACTIVE,
                )
            )

        # Then: no result escapes and every caller-owned byte and generation remains reusable
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert parameters.parameter_generation_id == parameter_generation
        assert state.parameter_generation_id == state_generation
        _assert_storage_unchanged(borrowed, snapshots)
