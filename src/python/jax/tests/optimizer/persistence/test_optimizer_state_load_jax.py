"""Physical ROCm tests for python_jax optimizer-state checkpoint upload."""

from typing import Literal

import pytest
from engine.graph_test_support import require_rocm_anchor

from kamerton_jax._internal import jax_backend, optimizer_device_adapter
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.optimizer import (
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner.training.optimizer_state import (
    compose_optimizer_state,
    compose_optimizer_state_load,
)
from optimizer.persistence.optimizer_persistence_test_support import optimizer_artifact
from optimizer.persistence.optimizer_persistence_test_support import state_tensors as _state_tensors
from optimizer.state.optimizer_state_test_support import (
    checkpoint_configuration as _configuration,
)
from optimizer.state.optimizer_state_test_support import (
    initialize_optimizer_for_test,
    tensor_bits,
)

type FailureSite = Literal["upload", "completion"]


@pytest.mark.rocm
class WhenPersistedOptimizerStateIsUploadedOnRocm:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param(
                "hybrid_blockwise_adamw8bit",
                id="hybrid_blockwise_adamw8bit",
            ),
        ),
    )
    def should_publish_exact_fresh_device_storage_when_all_members_authenticate(
        self,
        variant: OptimizerVariant,
    ) -> None:
        # Given: initialized ROCm parameters and exact canonical checkpoint bytes
        configuration = _configuration(variant)
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        fixture = optimizer_artifact(configuration, parameters.parameter_generation_id)

        # When: runner composition authenticates and uploads the complete state
        loaded = compose_optimizer_state_load(
            configuration,
            parameters,
            fixture.payloads,
            fixture.descriptor_identity,
        )

        # Then: all storage is exact, resident, complete, fresh, and mutually nonaliasing
        state = loaded.optimizer_state
        views = state_tensor_views(state)
        parameter_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in parameters
        }
        state_identities = {view.descriptor.storage_identity for view in views}
        assert state.parameter_generation_id == parameters.parameter_generation_id
        assert state.cohort_ages.update_count == 7
        assert loaded.neuron_reset_generation_ledger == fixture.ledger
        assert len(state_identities) == len(views)
        assert parameter_identities.isdisjoint(state_identities)
        assert all(jax_backend.device_identity(view) == ("kDLROCM", 0) for view in views)
        assert set(tensor_bits(state.cohort_ages.first_beta_product)) == {0x3F80_0000}
        if variant == "hybrid_blockwise_adamw8bit":
            first = state.parameter_states[0].first_moment
            assert type(first) is BlockwiseQ8MomentState
            assert set(tensor_bits(first.moment_code)) == {127}

    @pytest.mark.parametrize(
        "failure_site",
        (
            pytest.param("upload", id="upload_failure"),
            pytest.param("completion", id="completion_failure"),
        ),
    )
    def should_preserve_prior_authority_and_allow_retry_when_upload_fails(
        self,
        failure_site: FailureSite,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a live prior state and an injected third private upload failure
        configuration = _configuration("adamw32")
        parameters = initialize_optimizer_for_test(configuration, require_rocm_anchor())
        prior = compose_optimizer_state(configuration, parameters)
        prior_bits = tuple(tensor_bits(tensor) for tensor in _state_tensors(prior))
        fixture = optimizer_artifact(configuration, parameters.parameter_generation_id)
        function_name = "_upload_array" if failure_site == "upload" else "_await_completion"
        original = getattr(optimizer_device_adapter, function_name)
        call_count = 0

        def fail_third(*arguments: object, **keywords: object) -> object:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise RuntimeError(f"injected {failure_site} failure")
            return original(*arguments, **keywords)

        monkeypatch.setattr(optimizer_device_adapter, function_name, fail_third)

        # When: the complete private candidate cannot finish
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_state_load(
                configuration,
                parameters,
                fixture.payloads,
                fixture.descriptor_identity,
            )

        # Then: prior state/parameters remain reusable and restoring the adapter permits retry
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert tuple(tensor_bits(tensor) for tensor in _state_tensors(prior)) == prior_bits
        monkeypatch.setattr(optimizer_device_adapter, function_name, original)
        retried = compose_optimizer_state_load(
            configuration,
            parameters,
            fixture.payloads,
            fixture.descriptor_identity,
        )
        assert retried.optimizer_state.cohort_ages.update_count == 7
