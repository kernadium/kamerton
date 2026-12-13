"""Given/When/Then host contract for final graph RMSNorm backward."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import pytest
import torch
from kamerton_python_shared.graph.records import (
    OutputHeadBackwardRecord,
)

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ActivationCache
from kamerton_triton.engine.backward import (
    _backward_final_normalization,
)
from kamerton_triton.kernels import (
    KernelExecutionScope,
    RmsNormBackwardResult,
    RmsNormForwardCache,
)


def _view(values: object) -> TensorView:
    tensor = torch.tensor(values, dtype=torch.float32)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


class WhenGraphFinalNormalizationBackwardConsumesTheOutputHeadGradient:
    def should_invoke_the_matching_rms_cache_with_the_exact_graph_scope(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: the output-head result and retained final RMSNorm leaf cache
        normalized_gradient = _view([[0.25, 0.5], [0.75, 1.0]])
        output_head = OutputHeadBackwardRecord(
            normalized_gradient,
            _view([[1.5, -2.0]]),
            _view([-1.0]),
        )
        residual_gradient = _view([[0.1, 0.2], [0.3, 0.4]])
        scale_gradient = _view([0.6, -0.7])
        forward_cache = cast(RmsNormForwardCache, object())
        scope = KernelExecutionScope("batch_final_rms", "2" * 64)
        activation_cache = cast(
            ActivationCache,
            SimpleNamespace(
                final_normalization=SimpleNamespace(normalization=forward_cache),
                batch_identity=scope.batch_identity,
                parameter_generation_id=scope.parameter_generation_id,
            ),
        )
        calls: list[tuple[RmsNormForwardCache, TensorView, KernelExecutionScope]] = []

        def backward(
            cache: RmsNormForwardCache,
            result_gradient: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> RmsNormBackwardResult:
            assert _finite_phase is None
            calls.append((cache, result_gradient, observed_scope))
            return RmsNormBackwardResult(
                residual_gradient,
                scale_gradient,
                result_gradient.view_class,
            )

        monkeypatch.setattr(kernels, "rms_norm_backward", backward)

        # When: the private final-normalization boundary reverses the retained operation
        result = _backward_final_normalization(activation_cache, output_head)

        # Then: only the head's normalized gradient feeds the exact cache and scope
        assert calls == [(forward_cache, normalized_gradient, scope)]
        assert result.residual_gradient is residual_gradient
        assert result.normalization_scale_gradient is scale_gradient
