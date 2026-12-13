"""Physical ROCm proofs for complete python_jax optimizer reset transactions."""

from collections.abc import Callable

import jax
import numpy as np
import pytest
from engine.graph_test_support import graph_input, graph_target, require_rocm_anchor
from engine.parameters.initialization_authority_test_support import initialization_record_for

from kamerton_jax import kernels
from kamerton_jax._internal.optimizer_reset_adapter import (
    JaxOptimizerResetDeviceOperations,
)
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.engine import ParameterRegistry, backward, forward
from kamerton_jax.optimizer import (
    Binary32MomentState,
    BlockwiseQ8MomentState,
    OptimizerStateAndLedger,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_jax.optimizer.reset_program_ports import (
    ExecutedOptimizerResetProgramReceipt,
    OptimizerResetProgramRequest,
)
from kamerton_jax.runner.reset.optimizer_reset import compose_optimizer_reset
from kamerton_jax.runner.training.optimizer_state import (
    compose_optimizer_state,
    compose_optimizer_state_load,
)
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.reset.optimizer_reset_jax_test_support import (
    array,
    assert_reset_parameters,
    expected_reset_q8,
    nonzero_artifact,
    parameter_arrays,
    q8_encoding,
    selected_offsets,
    state_snapshot,
)
from optimizer.reset.optimizer_reset_test_support import ledger_for, reset_request
from optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    initialize_optimizer_for_test,
    optimizer_configuration,
)


def _fail_fifth_reset_program(
    original: Callable[
        [JaxOptimizerResetDeviceOperations, OptimizerResetProgramRequest],
        ExecutedOptimizerResetProgramReceipt,
    ],
) -> Callable[
    [JaxOptimizerResetDeviceOperations, OptimizerResetProgramRequest],
    ExecutedOptimizerResetProgramReceipt,
]:
    calls = 0

    def fail_fifth(
        operations: JaxOptimizerResetDeviceOperations,
        program: OptimizerResetProgramRequest,
    ) -> ExecutedOptimizerResetProgramReceipt:
        nonlocal calls
        calls += 1
        if calls == 5:
            raise RuntimeError("injected late physical reset failure")
        return original(operations, program)

    return fail_fifth


def _loaded_nonzero_state(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
) -> OptimizerStateAndLedger:
    fixture = nonzero_artifact(
        optimizer_artifact(configuration, parameters.parameter_generation_id)
    )
    return compose_optimizer_state_load(
        configuration,
        parameters,
        fixture.payloads,
        fixture.descriptor_identity,
    )


def _assert_arrays_equal(
    actual: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
) -> None:
    assert tuple(actual) == tuple(expected)
    for name, value in actual.items():
        np.testing.assert_array_equal(value, expected[name])


@pytest.mark.rocm
class WhenOptimizerResetRunsOnRocm:
    def should_reset_adamw32_parameters_moments_and_ages_when_programs_complete(self) -> None:
        # Given: nonzero resident moments, ages, and one authenticated parameter generation
        configuration = optimizer_configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        current = _loaded_nonzero_state(configuration, parameters)
        prior_parameters = parameter_arrays(parameters)
        prior_state = state_snapshot(current.optimizer_state)

        # When: runner privately executes and atomically adopts one reset generation
        result = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
            ),
            initialization_record=initialization_record_for(configuration),
        )

        # Then: exact material, zeroed moments, selected ages, and u64 receipt agree
        assert_reset_parameters(configuration, result.parameters)
        next_state = result.state_and_ledger.optimizer_state
        for parameter in next_state.parameter_states:
            if parameter.descriptor.graph_role not in (
                "block_up_projection_weight",
                "block_gate_projection_weight",
                "block_down_projection_weight",
            ):
                continue
            offsets = selected_offsets(parameter.descriptor, (1,))
            for expected_value, moment in (
                (np.float32(0.125), parameter.first_moment),
                (np.float32(0.25), parameter.second_moment),
            ):
                assert type(moment) is Binary32MomentState
                expected = np.full(parameter.descriptor.shape.dimensions, expected_value)
                expected.reshape(-1)[list(offsets)] = np.float32(0.0)
                np.testing.assert_array_equal(array(moment.values.tensor_view), expected)
        cohort = result.event.selected_slices[0].update_cohort_ordinal
        first_products = array(next_state.cohort_ages.first_beta_product.tensor_view)
        second_products = array(next_state.cohort_ages.second_beta_product.tensor_view)
        assert first_products[cohort] == np.float32(1.0)
        assert second_products[cohort] == np.float32(1.0)
        assert next_state.cohort_ages.update_count == 7
        assert next_state.parameter_generation_id == result.parameters.parameter_generation_id
        _assert_arrays_equal(parameter_arrays(parameters), prior_parameters)
        assert state_snapshot(current.optimizer_state) == prior_state

    def should_match_shared_q8_reencoding_when_selected_slices_share_blocks(self) -> None:
        # Given: canonical nonzero q8 state and two selections sharing physical blocks
        configuration = optimizer_configuration(
            "hybrid_blockwise_adamw8bit",
            OptimizerFixtureSettings(
                input_width=64,
                model_width=64,
                intermediate_width=64,
                output_width=64,
            ),
        )
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        current = _loaded_nonzero_state(configuration, parameters)
        expected = {
            parameter.descriptor.name.canonical_name: expected_reset_q8(parameter, (1, 2))
            for parameter in current.optimizer_state.parameter_states
            if parameter.descriptor.graph_role
            in (
                "block_up_projection_weight",
                "block_gate_projection_weight",
                "block_down_projection_weight",
            )
        }
        ambient_x64 = jax.config.x64_enabled

        # When: one grouped transaction executes the exact current q8 codec on device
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
            initialization_record=initialization_record_for(configuration),
        )

        # Then: codes/scales follow the shared codec's reset rule; ambient x64 is unchanged
        assert jax.config.x64_enabled == ambient_x64
        for parameter in result.state_and_ledger.optimizer_state.parameter_states:
            name = parameter.descriptor.name.canonical_name
            if name not in expected:
                continue
            assert type(parameter.first_moment) is BlockwiseQ8MomentState
            assert type(parameter.second_moment) is BlockwiseQ8MomentState
            actual = (
                q8_encoding(parameter.first_moment, "signed_first_moment"),
                q8_encoding(parameter.second_moment, "unsigned_second_moment"),
            )
            for actual_value, expected_value in zip(actual, expected[name], strict=True):
                np.testing.assert_array_equal(
                    actual_value.moment_code,
                    expected_value.moment_code,
                )
                np.testing.assert_array_equal(
                    actual_value.moment_scale,
                    expected_value.moment_scale,
                )
        assert result.state_and_ledger.optimizer_state.cohort_ages.update_count == 7

    def should_preserve_old_graph_state_and_cache_when_a_late_program_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: live state and cache plus a fifth-program physical failure
        configuration = optimizer_configuration(
            "adamw32",
            OptimizerFixtureSettings(
                input_width=3,
                model_width=4,
                intermediate_width=5,
                output_width=2,
                output_bias=False,
            ),
        )
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        current = OptimizerStateAndLedger(
            optimizer_state=compose_optimizer_state(configuration, parameters),
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        input_tensor = graph_input(parameters[0].tensor_view)
        target = graph_target("mean_squared_error", parameters[0].tensor_view)
        retained = forward(configuration, parameters, input_tensor, batch_identity="failed_reset")
        before_parameters = parameter_arrays(parameters)
        before_state = state_snapshot(current.optimizer_state)
        original: Callable[
            [JaxOptimizerResetDeviceOperations, OptimizerResetProgramRequest],
            ExecutedOptimizerResetProgramReceipt,
        ] = JaxOptimizerResetDeviceOperations.execute_optimizer_reset_program
        fail_fifth = _fail_fifth_reset_program(original)

        monkeypatch.setattr(
            JaxOptimizerResetDeviceOperations,
            "execute_optimizer_reset_program",
            fail_fifth,
        )

        # When: private reset fails, then the unchanged authorities are retried
        request = reset_request(
            configuration,
            parameters.parameter_generation_id,
            current.neuron_reset_generation_ledger,
        )
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_reset(
                configuration,
                parameters,
                current,
                request,
                initialization_record=initialization_record_for(configuration),
            )
        monkeypatch.setattr(
            JaxOptimizerResetDeviceOperations,
            "execute_optimizer_reset_program",
            original,
        )

        # Then: old bytes/cache remain usable; successful adoption only stales by generation
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        _assert_arrays_equal(parameter_arrays(parameters), before_parameters)
        assert state_snapshot(current.optimizer_state) == before_state
        assert backward(configuration, parameters, retained, target) is not None
        retained_retry = forward(
            configuration,
            parameters,
            input_tensor,
            batch_identity="successful_reset",
        )
        reset = compose_optimizer_reset(
            configuration,
            parameters,
            current,
            request,
            initialization_record=initialization_record_for(configuration),
        )
        with pytest.raises(kernels.KernelError) as stale:
            backward(configuration, reset.parameters, retained_retry, target)
        assert stale.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE
        assert backward(configuration, parameters, retained_retry, target) is not None

    def should_read_only_scalar_status_without_offloading_training_payloads(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one resident reset transaction and an observed device-get boundary
        configuration = optimizer_configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        current = OptimizerStateAndLedger(
            optimizer_state=compose_optimizer_state(configuration, parameters),
            neuron_reset_generation_ledger=ledger_for(configuration),
        )
        observed: list[tuple[tuple[int, ...], str]] = []
        original = jax.device_get

        def observe(value: jax.Array) -> object:
            observed.append((tuple(value.shape), str(value.dtype)))
            return original(value)

        monkeypatch.setattr(jax, "device_get", observe)

        # When: all seven programs complete before result publication
        compose_optimizer_reset(
            configuration,
            parameters,
            current,
            reset_request(
                configuration,
                parameters.parameter_generation_id,
                current.neuron_reset_generation_ledger,
            ),
            initialization_record=initialization_record_for(configuration),
        )

        # Then: only one scalar strict-status receipt per program crosses to host
        assert observed == [((), "bool")] * 7
