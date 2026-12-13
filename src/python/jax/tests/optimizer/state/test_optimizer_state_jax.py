"""Physical ROCm tests for python_jax optimizer state allocation and completion."""

import jax
import pytest
from engine.graph_test_support import require_rocm_anchor

from kamerton_jax._internal import jax_backend, optimizer_device_adapter
from kamerton_jax.optimizer import (
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner.training.optimizer_state import compose_optimizer_state
from optimizer.state.optimizer_state_test_support import (
    FailureSite,
    OptimizerFixtureSettings,
    initialize_optimizer_for_test,
    optimizer_configuration,
    tensor_bits,
)


@pytest.mark.rocm
class WhenOptimizerStateIsMaterializedOnRocm:
    def should_retain_exact_hybrid_patterns_in_fresh_device_storage(self) -> None:
        # Given: initialized parameters with q8-eligible 64-by-64 matrices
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

        # When: runner composition supplies the engine and device adapters
        state = compose_optimizer_state(configuration, parameters)

        # Then: all current patterns are exact, resident, fresh, and mutually nonaliasing
        first = state.parameter_states[0].first_moment
        second = state.parameter_states[0].second_moment
        assert type(first) is BlockwiseQ8MomentState
        assert type(second) is BlockwiseQ8MomentState
        assert set(tensor_bits(first.moment_code)) == {127}
        assert set(tensor_bits(second.moment_code)) == {0}
        assert set(tensor_bits(first.moment_scale)) == {0}
        assert set(tensor_bits(state.cohort_ages.first_beta_product)) == {0x3F80_0000}
        assert type(state.cohort_ages.update_count) is int
        assert state.cohort_ages.update_count == 0
        parameter_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in parameters
        }
        state_views = state_tensor_views(state)
        state_identities = {view.descriptor.storage_identity for view in state_views}
        assert len(state_identities) == len(state_views)
        assert parameter_identities.isdisjoint(state_identities)
        assert all(jax_backend.device_identity(view) == ("kDLROCM", 0) for view in state_views)

    @pytest.mark.parametrize(
        "failure_site",
        (
            pytest.param("allocation", id="allocation_failure"),
            pytest.param("completion", id="completion_failure"),
        ),
    )
    def should_preserve_parameters_and_allow_retry_when_device_transaction_fails(
        self,
        failure_site: FailureSite,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: live parameters and a third-call failure in allocation or completion
        configuration = optimizer_configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        generation = parameters.parameter_generation_id
        parameter_identities = tuple(
            entry.tensor_view.descriptor.storage_identity for entry in parameters
        )
        function_name = (
            "_materialize_uniform_array" if failure_site == "allocation" else "_await_completion"
        )
        original = getattr(optimizer_device_adapter, function_name)
        call_count = 0

        def fail_third(*arguments: object, **keywords: object) -> object:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise RuntimeError(f"injected {failure_site} failure")
            function = original
            return function(*arguments, **keywords)

        monkeypatch.setattr(optimizer_device_adapter, function_name, fail_third)

        # When: the third private device transaction refuses
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_state(configuration, parameters)

        # Then: no partial state changes parameter authority and restoring permits retry
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert parameters.parameter_generation_id == generation
        assert (
            tuple(entry.tensor_view.descriptor.storage_identity for entry in parameters)
            == parameter_identities
        )
        monkeypatch.setattr(optimizer_device_adapter, function_name, original)
        assert compose_optimizer_state(configuration, parameters).parameter_generation_id == (
            generation
        )

    def should_avoid_full_payload_offload_when_state_is_created(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: initialized parameters and a transfer boundary that rejects device_get
        configuration = optimizer_configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        calls: list[object] = []

        def reject_device_get(_value: object) -> object:
            calls.append(object())
            raise AssertionError("ordinary optimizer state creation must not download payloads")

        monkeypatch.setattr(jax, "device_get", reject_device_get)

        # When: the resident state transaction completes through the runner
        state = compose_optimizer_state(configuration, parameters)

        # Then: only exact host update-count metadata exists and no payload crossed to host
        assert state.parameter_generation_id == parameters.parameter_generation_id
        assert state.cohort_ages.update_count == 0
        assert calls == []
