"""Connected current-workload training composition using host-standing JAX storage."""

import numpy as np
import pytest
from optimizer.state.optimizer_state_test_support import (
    initialize_optimizer_for_test,
    optimizer_configuration,
)

from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import OptimizerVariant
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import backward, forward
from kamerton_jax.optimizer.state import state_tensor_views
from kamerton_jax.runner import TrainingStepRequest, compose_training_step
from kamerton_jax.runner.training.optimizer_state import compose_optimizer_state
from kamerton_jax.runner.training.optimizer_step import compose_optimizer_step


def _stored_bytes(view: TensorView) -> bytes:
    return np.asarray(jax_backend.copy_to_host(view)).tobytes()


class WhenCurrentTrainingUsesHostStandingStorage:
    @pytest.mark.parametrize(
        "variant",
        (
            pytest.param("adamw32", id="adamw32"),
            pytest.param("hybrid_blockwise_adamw8bit", id="hybrid_q8"),
        ),
    )
    def should_preserve_source_and_match_separate_steps_when_current_workloads_continue(
        self, monkeypatch: pytest.MonkeyPatch, variant: OptimizerVariant
    ) -> None:
        # Given: independently owned equal initial states and CPU storage standing for ROCm
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = optimizer_configuration(variant)
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        composed = initialize_optimizer_for_test(configuration, anchor)
        separate = initialize_optimizer_for_test(configuration, anchor)
        composed_state = compose_optimizer_state(configuration, composed)
        separate_state = compose_optimizer_state(configuration, separate)
        original = composed
        original_bytes = tuple(_stored_bytes(item.tensor_view) for item in original)

        # When: distinct per-step data drives two composed versus separately called transactions
        for step in range(2):
            input_tensor = jax_backend.admit_host_array_on_device(
                np.full((2, 2), 0.25 + step, dtype=np.float32), anchor
            )
            target = jax_backend.admit_host_array_on_device(
                np.full((2, 2), 0.125 * step, dtype=np.float32), anchor
            )
            label = f"current_training_{step}"
            result = compose_training_step(
                TrainingStepRequest(
                    configuration=configuration,
                    parameters=composed,
                    optimizer_state=composed_state,
                    input_tensor=input_tensor,
                    target=target,
                    batch_identity=label,
                )
            )
            predicted = forward(configuration, separate, input_tensor, batch_identity=label)
            differentiated = backward(configuration, separate, predicted, target)
            separate, separate_state = compose_optimizer_step(
                configuration, separate, differentiated.gradient_registry, separate_state
            )
            composed, composed_state = result.parameters, result.optimizer_state

            # Then: each complete generation, resident state byte, loss and update count agrees
            assert composed.parameter_generation_id == separate.parameter_generation_id
            assert composed_state.parameter_generation_id == composed.parameter_generation_id
            assert composed_state.cohort_ages.update_count == step + 1
            assert _stored_bytes(result.loss) == _stored_bytes(differentiated.loss)
            composed_views = (
                *(entry.tensor_view for entry in composed),
                *state_tensor_views(composed_state),
            )
            separate_views = (
                *(entry.tensor_view for entry in separate),
                *state_tensor_views(separate_state),
            )
            assert tuple(_stored_bytes(view) for view in composed_views) == tuple(
                _stored_bytes(view) for view in separate_views
            )
        assert tuple(_stored_bytes(item.tensor_view) for item in original) == (original_bytes)
