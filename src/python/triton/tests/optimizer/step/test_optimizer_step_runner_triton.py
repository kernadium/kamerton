"""Physical ROCm proof for the complete python_triton graph-to-optimizer transaction."""

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import OptimizerVariant
from kamerton_triton.data_type import NormalizedLayoutTransform
from kamerton_triton.engine import backward, forward, initialize
from kamerton_triton.optimizer import ALL_COHORTS_ACTIVE
from kamerton_triton.runner.training.optimizer_state import compose_optimizer_state
from kamerton_triton.runner.training.optimizer_step import compose_optimizer_step
from tests.optimizer.state.optimizer_state_test_support import optimizer_configuration
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


class WhenACompleteGraphGradientIsAppliedOnTheSelectedGpu:
    def should_atomically_adopt_one_matching_parameter_and_optimizer_generation(self) -> None:
        # Given: one real graph backward result and its fresh resident optimizer state
        configuration = optimizer_configuration(OptimizerVariant.ADAMW32)
        anchor = require_gpu_anchor()
        parameters = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        input_tensor = torch.tensor(((0.25, -0.75), (1.5, 0.5)), dtype=torch.float32, device=device)
        target_tensor = torch.tensor(
            ((-0.5, 0.25), (0.75, -1.0)), dtype=torch.float32, device=device
        )
        input_view = torch_backend.admit_tensor(input_tensor, NormalizedLayoutTransform.identity(2))
        target_view = torch_backend.admit_tensor(
            target_tensor, NormalizedLayoutTransform.identity(2)
        )
        forward_result = forward(
            configuration,
            parameters,
            input_view,
            batch_identity="batch_optimizer_graph_input_target",
        )
        gradients = backward(configuration, parameters, forward_result, target_view)
        state = compose_optimizer_state(configuration, parameters)
        prior_identities = {entry.tensor_view.descriptor.storage_identity for entry in parameters}

        # When: runner composition executes and privately authenticates every device candidate
        next_parameters, next_state = compose_optimizer_step(
            configuration,
            parameters,
            gradients.gradient_registry,
            state,
            freeze_selection=ALL_COHORTS_ACTIVE,
        )

        # Then: one fresh matching generation crosses the public boundary after all programs finish
        assert next_parameters.parameter_generation_id == next_state.parameter_generation_id
        assert next_parameters.parameter_generation_id != parameters.parameter_generation_id
        assert next_state.cohort_ages.update_count == 1
        assert prior_identities.isdisjoint(
            entry.tensor_view.descriptor.storage_identity for entry in next_parameters
        )
