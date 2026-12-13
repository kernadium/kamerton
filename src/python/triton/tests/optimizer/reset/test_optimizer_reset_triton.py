"""Physical ROCm proofs for complete python_triton optimizer reset transactions."""

from collections.abc import Callable

import numpy as np
import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.optimizer_reset_adapter import (
    TorchOptimizerResetDeviceOperations,
)
from kamerton_triton.configuration import (
    LossIdentity,
    OptimizerVariant,
)
from kamerton_triton.engine import backward, forward, initialize
from kamerton_triton.kernels import KernelError, KernelErrorCode
from kamerton_triton.optimizer import (
    Binary32MomentState,
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_triton.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
)
from kamerton_triton.runner.reset.optimizer_reset import compose_optimizer_reset
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from tests.engine.graph.graph_forward_test_support import graph_input, graph_target
from tests.optimizer.persistence.optimizer_persistence_test_support import ledger_for, state_bits
from tests.optimizer.reset.optimizer_reset_physical_test_support import (
    _array,
    _assert_hybrid_q8_reset,
    _assert_parameter_arrays_equal,
    _assert_reset_parameters,
    _fill_binary32_state,
    _parameter_arrays,
    _prepare_hybrid_q8_state,
    _selected_slice,
)
from tests.optimizer.reset.optimizer_reset_test_support import (
    reset_request,
)
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
    reset_authority,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenAdamW32ResetRunsOnTheSelectedGpu:
    def should_match_selected_reset_when_gpu_runs(self) -> None:
        # Given: one physical parameter registry with asymmetric nonzero resident optimizer state
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        _fill_binary32_state(state)
        prior_parameters = _parameter_arrays(parameters)
        prior_state = state_bits(state)
        current = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )

        # When: runner composes one authenticated reset and atomically adopts the result
        result = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
            ),
            authority=reset_authority(configuration),
        )

        # Then: reset values, moments, ages, evidence, and generation all publish together
        _assert_reset_parameters(configuration, result.parameters)
        next_state = result.state_and_ledger.optimizer_state
        for parameter in next_state.parameter_states:
            if parameter.descriptor.graph_role not in (
                "block_up_projection_weight",
                "block_gate_projection_weight",
                "block_down_projection_weight",
            ):
                continue
            selected = _selected_slice(parameter.descriptor, 1)
            for moment in (parameter.first_moment, parameter.second_moment):
                assert type(moment) is Binary32MomentState
                values = _array(moment.values.tensor_view).reshape(-1)
                assert tuple(values[index] for index in selected) == (0.0,) * len(selected)
                before = prior_state[moment.values.canonical_name]
                assert all(
                    values[index].view(np.uint32) == before[index]
                    for index in range(values.size)
                    if index not in selected
                )
        selected_ordinal = result.event.selected_slices[0].update_cohort_ordinal
        first_products = _array(next_state.cohort_ages.first_beta_product.tensor_view)
        second_products = _array(next_state.cohort_ages.second_beta_product.tensor_view)
        assert first_products[selected_ordinal] == np.float32(1.0)
        assert second_products[selected_ordinal] == np.float32(1.0)
        assert next_state.cohort_ages.update_count == state.cohort_ages.update_count
        assert next_state.parameter_generation_id == result.parameters.parameter_generation_id
        _assert_parameter_arrays_equal(_parameter_arrays(parameters), prior_parameters)


class WhenHybridResetRunsOnTheSelectedGpu:
    def should_reencode_q8_blocks_once_when_gpu_runs(self) -> None:
        # Given: canonical nonzero q8 encodings in all three resettable block matrices
        configuration = optimizer_configuration(
            OptimizerVariant.HYBRID_BLOCKWISE_ADAMW8BIT,
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
            ),
        )
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        expected, before_bytes = _prepare_hybrid_q8_state(state)
        current = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )

        # When: two reset selections intersect the same q8 blocks in one transaction
        result = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
                ((0, 1), (0, 2)),
            ),
            authority=reset_authority(configuration),
        )

        # Then: logical moments equal canonical reset state and untouched blocks stay byte-exact
        _assert_hybrid_q8_reset(result, expected, before_bytes)


class WhenPhysicalResetFailsBeforePublication:
    def should_leave_live_parameter_and_state_bytes_reusable_when_a_late_program_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one live generation and an injected failure after physical candidates complete
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        state = compose_optimizer_state(configuration, parameters)
        _fill_binary32_state(state)
        current = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        request = reset_request(
            configuration,
            parameters.parameter_generation_id,
            current.neuron_reset_generation_ledger,
        )
        parameter_before = _parameter_arrays(parameters)
        state_before = state_bits(state)
        original: Callable[
            [TorchOptimizerResetDeviceOperations, OptimizerResetProgramRequest],
            ExecutedOptimizerResetProgramReceipt,
        ] = TorchOptimizerResetDeviceOperations.execute_optimizer_reset_program
        calls = 0

        def fail_fifth(
            operations: TorchOptimizerResetDeviceOperations,
            program: OptimizerResetProgramRequest,
        ) -> ExecutedOptimizerResetProgramReceipt:
            nonlocal calls
            calls += 1
            if calls == 5:
                raise RuntimeError("injected late physical reset failure")
            return original(operations, program)

        monkeypatch.setattr(
            TorchOptimizerResetDeviceOperations,
            "execute_optimizer_reset_program",
            fail_fifth,
        )

        # When: the fifth program refuses and the same caller authorities are retried
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_reset(
                configuration,
                parameters,
                current,
                request,
                authority=reset_authority(configuration),
            )
        monkeypatch.setattr(
            TorchOptimizerResetDeviceOperations,
            "execute_optimizer_reset_program",
            original,
        )
        retried = compose_optimizer_reset(
            configuration, parameters, current, request, authority=reset_authority(configuration)
        )

        # Then: no partial generation escaped, all original bytes remain, and retry succeeds
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert calls == 5
        _assert_parameter_arrays_equal(_parameter_arrays(parameters), parameter_before)
        assert state_bits(state) == state_before
        assert retried.parameters.parameter_generation_id != parameters.parameter_generation_id


class WhenAResetGenerationReplacesLiveParameters:
    def should_stale_prior_graph_cache_without_consuming_it_when_backward_is_retried(self) -> None:
        # Given: a retained graph cache and one complete reset from its parameter generation
        configuration = optimizer_configuration(
            OptimizerVariant.ADAMW32,
            OptimizerFixtureSettings(
                input_width=3,
                model_width=4,
                intermediate_width=5,
                output_width=2,
                output_bias=False,
            ),
        )
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        _, input_view = graph_input(device)
        retained = forward(configuration, parameters, input_view, batch_identity="pre_reset_batch")
        state = compose_optimizer_state(configuration, parameters)
        current = OptimizerStateAndLedger(
            optimizer_state=state,
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        reset = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
            ),
            authority=reset_authority(configuration),
        )
        _, target = graph_target(LossIdentity.MEAN_SQUARED_ERROR, device)

        # When: backward sees the replaced generation before the old cache is claimed
        with pytest.raises(KernelError) as stale:
            backward(configuration, reset.parameters, retained, target)
        retry = backward(configuration, parameters, retained, target)

        # Then: reset invalidates the old cache structurally and mismatch does not consume it
        assert stale.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        assert retry.gradient_registry.source_parameter_generation_id == (
            parameters.parameter_generation_id
        )
