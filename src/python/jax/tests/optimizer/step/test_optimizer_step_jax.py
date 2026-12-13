"""Physical ROCm proofs for python_jax device-resident AdamW optimizer programs."""

import jax
import numpy as np
import pytest
from engine.graph_test_support import graph_input, graph_target, require_rocm_anchor
from engine.parameters.initialization_authority_test_support import initialization_record_for
from kamerton_canonical.diagnostics.tolerance_comparison import ComparisonNoEvidence

from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.optimizer_device_adapter import JaxOptimizerDeviceOperations
from kamerton_jax._internal.optimizer_step_adapter import (
    JaxOptimizerStepDeviceOperations,
)
from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import ParameterRegistry, backward, forward
from kamerton_jax.optimizer import (
    OptimizerStateError,
    OptimizerStateErrorCode,
    OptimizerStepRequest,
    apply_step,
    create_state,
)
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner.reset.optimizer_reset import (
    OptimizerResetPublication,
    compose_optimizer_reset,
)
from kamerton_jax.runner.training.optimizer_state import compose_optimizer_state_load
from kamerton_jax.runner.training.optimizer_step import compose_optimizer_step
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.reset.optimizer_reset_jax_test_support import nonzero_artifact
from optimizer.reset.optimizer_reset_test_support import reset_request
from optimizer.state.optimizer_state_test_support import (
    FixedGradientSource,
    FixedParameterSource,
    OptimizerFixtureSettings,
    initialize_optimizer_for_test,
    optimizer_configuration,
)
from optimizer.step.optimizer_step_jax_test_support import (
    array,
    assert_float32_bits_equal,
    assert_state_matches_canonical,
    canonical_state,
    canonical_step,
    compare_without_unproved_elementary_route,
    gradient_parameters,
    physical_sources,
    registry_parameters,
    result_parameters,
)


def _assert_parameters_equal(
    actual: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
) -> None:
    assert tuple(actual) == tuple(expected)
    for name, value in actual.items():
        assert_float32_bits_equal(value, expected[name])


def _snapshot_views(views: tuple[TensorView, ...]) -> tuple[tuple[object, bytes], ...]:
    return tuple(
        (view.descriptor.storage_identity, array(view).tobytes(order="C")) for view in views
    )


def _assert_unbound_elementary_route(result: object) -> None:
    assert type(result) is ComparisonNoEvidence
    assert result.reason_id == "unresolved_elementary_function_envelope"
    assert result.detail_ids


def _runner_configuration() -> ConfigurationRecord:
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


def _hybrid_configuration() -> ConfigurationRecord:
    return optimizer_configuration(
        "hybrid_blockwise_adamw8bit",
        OptimizerFixtureSettings(
            input_width=64,
            model_width=64,
            intermediate_width=64,
            output_width=64,
            output_bias=False,
            learning_rate=0.125,
            beta_one=0.5,
            beta_two=0.25,
            optimizer_epsilon=0.125,
            weight_decay=0.0,
        ),
    )


def _reset_publication(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
) -> OptimizerResetPublication:
    fixture = nonzero_artifact(
        optimizer_artifact(configuration, parameters.parameter_generation_id)
    )
    loaded = compose_optimizer_state_load(
        configuration,
        parameters,
        fixture.payloads,
        fixture.descriptor_identity,
    )
    return compose_optimizer_reset(
        configuration,
        parameters,
        loaded,
        reset_request(
            configuration,
            parameters.parameter_generation_id,
            loaded.neuron_reset_generation_ledger,
        ),
        initialization_record=initialization_record_for(configuration),
    )


@pytest.mark.rocm
class WhenAdamW32RunsOnTheSelectedGpu:
    def should_match_canonical_nonsquare_roles_without_decaying_output_bias(self) -> None:
        # Given: asymmetric non-square parameters and a zero-gradient output bias
        configuration = _runner_configuration()
        anchor = require_rocm_anchor()
        parameters, gradients, host_parameters, host_gradients = physical_sources(
            configuration,
            anchor,
            hybrid=False,
        )
        state = create_state(configuration, parameters, JaxOptimizerDeviceOperations())
        expected = canonical_step(configuration, host_parameters, host_gradients)

        # When: every all-active role executes through the project-owned JAX programs
        result = apply_step(
            configuration,
            OptimizerStepRequest(parameters, gradients, state),
            JaxOptimizerStepDeviceOperations(),
        )

        # Then: all numeric state matches and the bias remains unchanged without decay
        _assert_parameters_equal(result_parameters(result), dict(expected.parameter_registry))
        assert_state_matches_canonical(result.optimizer_state, expected.optimizer_state)
        bias_name = "output_projection.bias"
        assert_float32_bits_equal(
            result_parameters(result)[bias_name],
            host_parameters[bias_name],
        )


@pytest.mark.rocm
class WhenHybridBlockwiseAdamWRunsOnTheSelectedGpu:
    def should_match_canonical_parameters_and_exact_q8_state_after_two_steps(self) -> None:
        # Given: q8-eligible resident matrices with asymmetric gradients
        configuration = _hybrid_configuration()
        anchor = require_rocm_anchor()
        parameters, gradients, host_parameters, host_gradients = physical_sources(
            configuration,
            anchor,
            hybrid=True,
        )
        state = create_state(configuration, parameters, JaxOptimizerDeviceOperations())
        expected_first = canonical_step(configuration, host_parameters, host_gradients)

        # When: one lossy persisted q8 result feeds the second resident update
        first = apply_step(
            configuration,
            OptimizerStepRequest(parameters, gradients, state),
            JaxOptimizerStepDeviceOperations(),
        )
        second_parameters = FixedParameterSource(
            generation_id=first.parameters.parameter_generation_id,
            views=tuple(binding.tensor_view for binding in first.parameters.bindings),
        )
        second_gradients = FixedGradientSource(
            configuration,
            generation_id=first.parameters.parameter_generation_id,
            batch_identity="optimizer_step_physical_second",
            views=gradients.views,
        )
        second = apply_step(
            configuration,
            OptimizerStepRequest(second_parameters, second_gradients, first.optimizer_state),
            JaxOptimizerStepDeviceOperations(),
        )
        repeated = apply_step(
            configuration,
            OptimizerStepRequest(second_parameters, second_gradients, first.optimizer_state),
            JaxOptimizerStepDeviceOperations(),
        )
        expected_second = canonical_step(
            configuration,
            expected_first.parameter_registry,
            host_gradients,
            expected_first.optimizer_state,
        )

        # Then: persisted state/self-repeat stay exact while JAX elementary math stays unbound
        _assert_parameters_equal(result_parameters(first), dict(expected_first.parameter_registry))
        assert_state_matches_canonical(first.optimizer_state, expected_first.optimizer_state)
        assert_state_matches_canonical(second.optimizer_state, expected_second.optimizer_state)
        _assert_parameters_equal(result_parameters(repeated), result_parameters(second))
        assert_state_matches_canonical(repeated.optimizer_state, expected_second.optimizer_state)
        _assert_unbound_elementary_route(
            compare_without_unproved_elementary_route(
                configuration,
                (
                    expected_first.parameter_registry,
                    host_gradients,
                    expected_first.optimizer_state,
                ),
                (result_parameters(second), second.optimizer_state),
            )
        )


@pytest.mark.rocm
class WhenPostResetStateFeedsTheEngineRunner:
    def should_advance_nonuniform_products_and_stale_only_the_old_generation(self) -> None:
        # Given: a reset makes one cohort fresh within otherwise aged device products
        configuration = _runner_configuration()
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        reset = _reset_publication(configuration, parameters)
        input_tensor = graph_input(reset.parameters[0].tensor_view)
        target = graph_target("mean_squared_error", reset.parameters[0].tensor_view)
        retained = forward(
            configuration,
            reset.parameters,
            input_tensor,
            batch_identity="optimizer_step_gradients",
        )
        gradients = backward(configuration, reset.parameters, retained, target).gradient_registry
        stale_candidate = forward(
            configuration,
            reset.parameters,
            input_tensor,
            batch_identity="optimizer_step_stale_cache",
        )
        host_parameters = registry_parameters(reset.parameters)
        expected = canonical_step(
            configuration,
            host_parameters,
            gradient_parameters(gradients),
            canonical_state(configuration, host_parameters, reset.state_and_ledger.optimizer_state),
        )

        # When: the runner adopts one complete matching parameter/state generation
        next_parameters, next_state = compose_optimizer_step(
            configuration,
            reset.parameters,
            gradients,
            reset.state_and_ledger.optimizer_state,
        )

        # Then: nonuniform ages drive exact updates and only old-generation cache use is refused
        assert (
            np.unique(
                array(
                    reset.state_and_ledger.optimizer_state.cohort_ages.first_beta_product.tensor_view
                )
            ).size
            == 2
        )
        assert_state_matches_canonical(next_state, expected.optimizer_state)
        _assert_unbound_elementary_route(
            compare_without_unproved_elementary_route(
                configuration,
                (
                    host_parameters,
                    gradient_parameters(gradients),
                    canonical_state(
                        configuration,
                        host_parameters,
                        reset.state_and_ledger.optimizer_state,
                    ),
                ),
                (registry_parameters(next_parameters), next_state),
            )
        )
        with pytest.raises(kernels.KernelError) as captured:
            backward(configuration, next_parameters, stale_candidate, target)
        assert captured.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE
        assert backward(configuration, reset.parameters, stale_candidate, target) is not None


@pytest.mark.rocm
class WhenAResidentOptimizerProgramRejectsNonfiniteInput:
    def should_preserve_all_borrowed_storage_and_allow_a_finite_retry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one nonfinite gradient among real programs that all complete on device
        configuration = _runner_configuration()
        anchor = require_rocm_anchor()
        parameters, gradients, _host_parameters, _host_gradients = physical_sources(
            configuration,
            anchor,
            hybrid=False,
        )
        state = create_state(configuration, parameters, JaxOptimizerDeviceOperations())
        invalid_views = list(gradients.views)
        invalid_values = np.asarray(array(invalid_views[1]), dtype=np.float32)
        invalid_values.flat[0] = np.float32(np.inf)
        invalid_views[1] = jax_backend.admit_host_array_on_device(invalid_values, anchor)
        invalid = FixedGradientSource(
            configuration,
            batch_identity="optimizer_step_nonfinite",
            views=tuple(invalid_views),
        )
        borrowed = (*parameters.views, *gradients.views, *state_tensor_views(state))
        before = _snapshot_views(borrowed)
        observed: list[tuple[tuple[int, ...], str]] = []
        original_device_get = jax.device_get

        def observe_status(value: jax.Array) -> object:
            observed.append((tuple(value.shape), str(value.dtype)))
            if value.shape:
                raise AssertionError("ordinary optimizer apply must not offload tensor payloads")
            return original_device_get(value)

        monkeypatch.setattr(jax, "device_get", observe_status)

        # When: the transaction's one aggregated status read refuses and the state is retried
        with pytest.raises(OptimizerStateError) as captured:
            apply_step(
                configuration,
                OptimizerStepRequest(parameters, invalid, state),
                JaxOptimizerStepDeviceOperations(),
            )
        monkeypatch.setattr(jax, "device_get", original_device_get)
        retry = apply_step(
            configuration,
            OptimizerStepRequest(parameters, gradients, state),
            JaxOptimizerStepDeviceOperations(),
        )

        # Then: only scalar status crossed and no live parameter or state was changed
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert observed == [((), "bool")]
        assert _snapshot_views(borrowed) == before
        assert retry.optimizer_state.cohort_ages.update_count == 1
