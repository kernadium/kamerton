"""Physical-device tests for python_triton optimizer-state allocation and completion."""

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.engine import initialize
from kamerton_triton.optimizer import (
    BlockwiseQ8MomentState,
    OptimizerStateError,
    OptimizerStateErrorCode,
)
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from tests.optimizer.state.optimizer_state_test_support import (
    OptimizerFixtureSettings,
    optimizer_configuration,
    tensor_bits,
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


class WhenOptimizerStateIsMaterializedOnTheSelectedGpu:
    def should_retain_exact_hybrid_patterns_when_all_device_transactions_complete(self) -> None:
        # Given: an initialized parameter generation with q8-eligible 64-by-64 matrices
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

        # When: runner composition supplies the Triton parameter and device-operation adapters
        state = compose_optimizer_state(configuration, parameters)

        # Then: exact codes/scales and ages reside in fresh storage on the same physical GPU
        first = state.parameter_states[0].first_moment
        second = state.parameter_states[0].second_moment
        assert type(first) is BlockwiseQ8MomentState
        assert type(second) is BlockwiseQ8MomentState
        assert set(tensor_bits(first.moment_code)) == {127}
        assert set(tensor_bits(second.moment_code)) == {0}
        assert set(tensor_bits(first.moment_scale)) == {0}
        assert set(tensor_bits(state.cohort_ages.first_beta_product)) == {0x3F80_0000}
        parameter_identities = {
            entry.tensor_view.descriptor.storage_identity for entry in parameters
        }
        state_views = (
            first.moment_code.tensor_view,
            first.moment_scale.tensor_view,
            second.moment_code.tensor_view,
            second.moment_scale.tensor_view,
            state.cohort_ages.first_beta_product.tensor_view,
            state.cohort_ages.second_beta_product.tensor_view,
        )
        assert all(torch_backend.has_executable_gpu_device(view) for view in state_views)
        assert all(
            view.descriptor.storage_identity not in parameter_identities for view in state_views
        )

    @pytest.mark.parametrize(
        "failure_site",
        ("allocation", "completion"),
        ids=("allocation_failure", "completion_failure"),
    )
    def should_preserve_parameters_and_allow_retry_when_device_transaction_fails(
        self,
        failure_site: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a small live generation and failure after earlier device buffers succeeded
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(require_gpu_anchor()),
            initialization_input=initialization_input(),
        )
        original_generation = parameters.parameter_generation_id
        original_versions = tuple(
            torch_backend.mutation_version(entry.tensor_view) for entry in parameters
        )
        function_name = (
            "allocate_tensor" if failure_site == "allocation" else "synchronize_current_stream"
        )
        function_owner = torch_backend
        original = getattr(function_owner, function_name)
        call_count = 0

        def fail_third(*arguments: object, **keywords: object) -> object:
            nonlocal call_count
            call_count += 1
            if call_count == 3:
                raise RuntimeError(f"injected {failure_site} failure")
            return original(*arguments, **keywords)

        monkeypatch.setattr(function_owner, function_name, fail_third)

        # When: the third allocation or completion transaction refuses
        with pytest.raises(OptimizerStateError) as captured:
            compose_optimizer_state(configuration, parameters)

        # Then: parameters retain authority and restoring the adapter permits an exact retry
        assert captured.value.code is OptimizerStateErrorCode.DEVICE_OPERATION_FAILED
        assert parameters.parameter_generation_id == original_generation
        assert (
            tuple(torch_backend.mutation_version(entry.tensor_view) for entry in parameters)
            == original_versions
        )
        monkeypatch.setattr(function_owner, function_name, original)
        retried = compose_optimizer_state(configuration, parameters)
        assert retried.parameter_generation_id == original_generation
