"""Given/When/Then checks for the retained parameter owner at reset publication."""

from dataclasses import dataclass, replace

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import OptimizerVariant, ParameterShapePlan
from kamerton_triton.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
    create_state,
)
from kamerton_triton.optimizer.ports import OptimizerParameterSnapshot
from kamerton_triton.optimizer.reset import OptimizerResetPorts, reset_state
from kamerton_triton.optimizer.state import _retained_parameter_views
from tests.optimizer.persistence.optimizer_persistence_test_support import ledger_for, state_bits
from tests.optimizer.reset.optimizer_reset_test_support import (
    FixedResetOperations,
    reset_material_provider,
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    FixedDeviceOperations,
    FixedParameterSource,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_record_for,
)


@dataclass(slots=True)
class _ReboundParameterSource:
    """Change only one view owner after private reset execution has completed."""

    source: FixedParameterSource
    parameter_index: int
    calls: int = 0
    observed: OptimizerParameterSnapshot | None = None

    def snapshot(self, plan: ParameterShapePlan) -> OptimizerParameterSnapshot:
        self.calls += 1
        snapshot = self.source.snapshot(plan)
        if self.calls == 1:
            return snapshot
        bindings = list(snapshot.bindings)
        original = bindings[self.parameter_index]
        bindings[self.parameter_index] = replace(
            original,
            tensor_view=torch_backend.admit_contiguous_tensor(
                torch_backend.logical_tensor(original.tensor_view)
            ),
        )
        self.observed = replace(snapshot, bindings=tuple(bindings))
        return self.observed


class WhenResetParameterOwnerChangesDuringExecution:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param(OptimizerVariant.ADAMW32, id="adamw32"),
            pytest.param(
                OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    @pytest.mark.parametrize(
        "parameter_index",
        (
            pytest.param(0, id="first_parameter"),
            pytest.param(-1, id="last_parameter"),
        ),
    )
    def should_refuse_rebound_view_and_allow_retry_when_storage_and_generation_match(
        self,
        variant: OptimizerVariant,
        parameter_index: int,
    ) -> None:
        # Given: unchanged storage and generation but a replacement owner at final preflight
        configuration = optimizer_configuration(variant)
        original = FixedParameterSource()
        state = create_state(configuration, original, FixedDeviceOperations())
        current = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        request = reset_request(
            configuration,
            original.generation_id,
            current.neuron_reset_generation_ledger,
        )
        before = state_bits(state)
        owners = _retained_parameter_views(state)
        source = _ReboundParameterSource(original, parameter_index)
        device = FixedResetOperations()

        # When: every private program completes before the source changes its view owner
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

        # Then: publication refuses the changed owner without consuming the original state
        assert captured.value.code is OptimizerStateErrorCode.PARAMETER_SOURCE_FAILED
        assert source.calls == 2
        assert device.program_requests
        assert source.observed is not None
        rebound = source.observed.bindings[parameter_index].tensor_view
        assert rebound is not owners[parameter_index]
        assert rebound.descriptor == owners[parameter_index].descriptor
        assert source.observed.parameter_generation_id == state.parameter_generation_id
        assert state_bits(state) == before
        assert _retained_parameter_views(state) is owners
        retry = reset_state(
            configuration,
            original,
            current,
            request,
            OptimizerResetPorts(
                initialization_record=initialization_record_for(configuration),
                reset_material_provider=reset_material_provider(configuration),
                device_operations=FixedResetOperations(),
            ),
        )
        assert retry.parameters.parameter_generation_id != state.parameter_generation_id
        assert all(
            binding.tensor_view is retained
            for binding, retained in zip(
                retry.parameters.bindings,
                _retained_parameter_views(retry.state_and_ledger.optimizer_state),
                strict=True,
            )
        )
        assert state_bits(state) == before
