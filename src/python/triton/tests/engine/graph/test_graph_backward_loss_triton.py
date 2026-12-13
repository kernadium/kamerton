"""Given/When/Then physical-device proof for selected graph-loss backward."""

from __future__ import annotations

import pytest
import torch
from kamerton_python_test_support.graph_operations import trace_operations

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import LossIdentity
from kamerton_triton.data_type import (
    TensorViewClass,
)
from kamerton_triton.engine import forward, initialize
from kamerton_triton.engine.backward import _backward_selected_loss
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import KernelExecutionScope
from tests.engine.graph.graph_forward_test_support import (
    admitted_graph_configuration,
    graph_input,
    graph_target,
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


def _trace_loss_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return trace_operations(
        monkeypatch,
        kernels,
        (
            "mean_squared_error_forward",
            "mean_squared_error_backward",
            "softmax_cross_entropy_forward",
            "softmax_cross_entropy_backward",
        ),
    )


def _expected_loss_backward(
    loss_identity: LossIdentity,
    output: torch.Tensor,
    target: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        difference = output - target
        return torch.mean(difference * difference), 2.0 * difference / output.numel()
    shifted = output - torch.max(output, dim=1, keepdim=True).values
    exponentials = torch.exp(shifted)
    probability = exponentials / torch.sum(exponentials, dim=1, keepdim=True)
    target_indices = target.to(torch.int64)
    selected = output[torch.arange(output.shape[0], device=output.device), target_indices]
    loss = torch.mean(torch.logsumexp(output, dim=1) - selected)
    one_hot = torch.nn.functional.one_hot(
        target_indices,
        num_classes=output.shape[1],
    ).to(torch.float32)
    return loss, (probability - one_hot) / output.shape[0]


class WhenGraphSelectedLossBackwardRunsOnGpu:
    @pytest.mark.parametrize(
        "loss_identity",
        (
            LossIdentity.MEAN_SQUARED_ERROR,
            LossIdentity.SOFTMAX_CROSS_ENTROPY,
        ),
        ids=("mean_squared_error", "softmax_cross_entropy"),
    )
    def should_match_independent_torch_and_preserve_graph_cache_authority(
        self,
        loss_identity: LossIdentity,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one complete graph output and a target for the configured closed loss
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(loss_identity=loss_identity)
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        _, input_view = graph_input(device)
        forward_result = forward(
            configuration,
            registry,
            input_view,
            batch_identity="batch_backward_loss",
        )
        target_tensor, target = graph_target(
            loss_identity,
            device,
            mean_squared_error_storage=((0.25, -0.5), (1.5, 0.75)),
        )
        output_tensor = torch_backend.logical_tensor(forward_result.output)
        expected_loss, expected_gradient = _expected_loss_backward(
            loss_identity,
            output_tensor,
            target_tensor,
        )
        calls = _trace_loss_operations(monkeypatch)

        # When: the bounded graph-backward slice evaluates and reverses only its selected loss
        result = _backward_selected_loss(
            configuration.require_workload(),
            forward_result.activation_cache,
            target,
            device_operations=registry.device_operations,
        )

        # Then: only the selected pair executes and fresh exact graph gradients return
        stem = loss_identity.value
        assert tuple(calls) == (f"{stem}_forward", f"{stem}_backward")
        torch.testing.assert_close(
            torch_backend.logical_tensor(result.loss),
            expected_loss,
            rtol=2.0e-6,
            atol=2.0e-6,
        )
        torch.testing.assert_close(
            torch_backend.logical_tensor(result.output_gradient),
            expected_gradient,
            rtol=2.0e-6,
            atol=2.0e-6,
        )
        assert result.loss.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        assert result.output_gradient.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        identities = {
            forward_result.output.descriptor.storage_identity,
            target.descriptor.storage_identity,
            result.loss.descriptor.storage_identity,
            result.output_gradient.descriptor.storage_identity,
        }
        assert len(identities) == 4
        scope = KernelExecutionScope(
            "batch_backward_loss",
            registry.parameter_generation_id,
        )
        assert (
            require_activation_cache(
                forward_result.activation_cache,
                configuration.configuration_sha256,
                scope,
                registry,
            )
            is forward_result.activation_cache
        )
