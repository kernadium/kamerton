"""Host proof that training state admission precedes every graph numerical phase."""

from dataclasses import replace
from typing import Never, cast

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    OptimizerVariant,
    plan_parameter_shapes,
)
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.optimizer import (
    ALL_COHORTS_ACTIVE,
    OptimizerState,
    OptimizerStateError,
    OptimizerStateErrorCode,
    create_state,
)
from kamerton_triton.runner.training import training_step
from kamerton_triton.runner.training.training_step import TrainingStepRequest, compose_training_step
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device


class _GraphReachedError(RuntimeError):
    """Test sentinel at the first numerical graph call, never a numerical substitute."""


def _stop_at_graph(*_args: object, **_kwargs: object) -> Never:
    raise _GraphReachedError("graph execution reached")


def _forbid_readback(*_args: object) -> Never:
    raise AssertionError("native state admission attempted payload readback")


def _parameters(configuration: AdmittedConfiguration) -> ParameterRegistry:
    plan = plan_parameter_shapes(configuration.model_configuration)
    source = FixedParameterSource()
    snapshot = source.snapshot(plan)
    anchor = torch_backend.admit_contiguous_tensor(torch.empty((1,), dtype=torch.float32))
    return ParameterRegistry._create(
        plan, source.views, snapshot.parameter_generation_id, torch_engine_device(anchor)
    )


def _request(variant: OptimizerVariant, monkeypatch: pytest.MonkeyPatch) -> TrainingStepRequest:
    configuration = optimizer_configuration(variant)
    # Only the device-location predicate is replaced for metadata-only host owners.
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    parameters = _parameters(configuration)
    state = create_state(
        configuration, ParameterRegistrySource(parameters), FixedDeviceOperations()
    )
    operand = torch_backend.admit_contiguous_tensor(torch.zeros((2, 2), dtype=torch.float32))
    monkeypatch.setattr(training_step, "forward", _stop_at_graph)
    monkeypatch.setattr(torch_backend, "iter_tensor_payload_bits", _forbid_readback)
    return TrainingStepRequest(
        configuration=configuration,
        parameters=parameters,
        optimizer_state=state,
        input_tensor=operand,
        target=operand,
        batch_identity="authenticated_training_transaction",
        freeze_selection=ALL_COHORTS_ACTIVE,
    )


def _invalid_request(request: TrainingStepRequest, mutation: str) -> TrainingStepRequest:
    state = request.optimizer_state
    if mutation == "cross_fork":
        return replace(request, parameters=_parameters(request.configuration))
    if mutation == "generation":
        state = replace(state, parameter_generation_id="ab" * 32)
    elif mutation == "inventory":
        first = state.parameter_states[0]
        first = replace(first, first_moment=first.second_moment)
        state = replace(state, parameter_states=(first, *state.parameter_states[1:]))
    elif mutation == "beta":
        return replace(
            request,
            configuration=optimizer_configuration(
                state.optimizer_variant, OptimizerFixtureSettings(beta_one=0.8)
            ),
        )
    elif mutation == "overflow":
        state = replace(state, cohort_ages=replace(state.cohort_ages, update_count=(1 << 64) - 1))
    else:
        state = cast(OptimizerState, object())
    return replace(request, optimizer_state=state)


@pytest.mark.parametrize(
    "variant",
    [OptimizerVariant.ADAMW32, OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT],
    ids=["adamw32", "hybrid_q8"],
)
class WhenTrainingStepAuthenticatesTheIncomingState:
    @pytest.mark.parametrize(
        "mutation",
        ["cross_fork", "generation", "inventory", "beta", "overflow", "foreign"],
        ids=["cross_fork", "generation", "inventory", "beta", "overflow", "foreign"],
    )
    def should_reject_incompatible_or_unupdatable_state_before_forward(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant, mutation: str
    ) -> None:
        # Given: exact host structural owners with one invalid incoming state/parameter relationship
        original = _request(variant, monkeypatch)
        request = _invalid_request(original, mutation)

        # When: native composition admits the source transaction before graph work
        with pytest.raises(OptimizerStateError) as failure:
            compose_training_step(request)

        # Then: the existing optimizer error precedes the graph sentinel and preserves the source
        expected = (
            OptimizerStateErrorCode.UPDATE_COUNT_OVERFLOW
            if mutation == "overflow"
            else OptimizerStateErrorCode.OPTIMIZER_STATE_MISMATCH
        )
        assert failure.value.code is expected
        assert original.optimizer_state.cohort_ages.update_count == 0
        assert (
            original.parameters.parameter_generation_id
            == original.optimizer_state.parameter_generation_id
        )

    def should_admit_compatible_changed_configuration_without_rebinding_source_provenance(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant
    ) -> None:
        # Given: a current target changes learning rate without changing persisted compatibility
        original = _request(variant, monkeypatch)
        target = optimizer_configuration(variant, OptimizerFixtureSettings(learning_rate=0.02))
        assert target.configuration_sha256 != original.configuration.configuration_sha256
        request = replace(original, configuration=target)

        # When: successful metadata-only admission reaches the first graph numerical call
        with pytest.raises(_GraphReachedError):
            compose_training_step(request)

        # Then: no full-configuration-equality shortcut or source provenance rewrite was introduced
        assert (
            original.optimizer_state.identity.configuration_sha256
            == original.configuration.configuration_sha256
        )
        assert original.optimizer_state.cohort_ages.update_count == 0
