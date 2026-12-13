"""Given/When/Then host proof that graph forward uses the public compound boundary."""

import importlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Never, cast

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.forward_runtime import TorchEngineDeviceOperations
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.engine.forward import _forward_block, _ForwardExecution
from kamerton_triton.engine.parameters._compute_parameters import ComputeParameterRegistry
from kamerton_triton.kernels import (
    KernelExecutionScope,
    ResidualForwardResult,
    RmsNormForwardCache,
    RmsNormForwardResult,
)
from kamerton_triton.kernels._nonfinite import (
    NonfinitePhase,
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.kernels.activation.activation_test_support import install_fake_route

forward_module = importlib.import_module("kamerton_triton.engine.forward")


def _view(shape: tuple[int, ...], value: float) -> TensorView:
    return torch_backend.admit_contiguous_tensor(torch.full(shape, value, dtype=torch.float32))


def _refuse_silu(*_arguments: object, **_keywords: object) -> Never:
    raise AssertionError("graph SwiGLU must not invoke the standalone SiLU store")


class WhenGraphForwardComposesRawGateSwiGlu:
    def should_retain_raw_operands_without_a_silu_store_when_block_executes(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one real compound wrapper with structural doubles for surrounding operators
        configuration = admitted_graph_configuration()
        module = install_fake_route(monkeypatch)
        residual = _view((2, 4), 1.0)
        normalized = _view((2, 4), 2.0)
        up = _view((2, 5), 3.0)
        gate = _view((2, 5), -4.0)
        delta = _view((2, 4), 5.0)
        next_residual = _view((2, 4), 6.0)
        scale = _view((4,), 1.0)
        phase = begin_nonfinite_phase(residual)
        projections: Iterator[TensorView] = iter((up, gate, delta))
        inputs: list[TensorView] = []

        def project(
            input_tensor: TensorView,
            _weight: TensorView,
            finite_phase: NonfinitePhase,
            _operations: object,
        ) -> TensorView:
            assert finite_phase is phase
            inputs.append(input_tensor)
            return next(projections)

        normalization = RmsNormForwardResult(
            normalized, cast(RmsNormForwardCache, object()), residual.view_class, scale.view_class
        )
        monkeypatch.setattr(kernels, "rms_norm_forward", lambda *_args, **_kwargs: normalization)
        monkeypatch.setattr(forward_module, "_project", project)
        monkeypatch.setattr(kernels, "silu_forward", _refuse_silu)
        monkeypatch.setattr(
            kernels,
            "residual_forward",
            lambda *_args, **_kwargs: ResidualForwardResult(
                next_residual, residual.view_class, delta.view_class
            ),
        )
        parameters = cast(
            ParameterRegistry,
            {
                "blocks.00000000." + name: SimpleNamespace(tensor_view=scale)
                for name in (
                    "normalization_scale",
                    "up_projection.weight",
                    "gate_projection.weight",
                    "down_projection.weight",
                )
            },
        )
        execution = _ForwardExecution(
            configuration.configuration_sha256,
            configuration,
            cast(ComputeParameterRegistry, parameters),
            KernelExecutionScope("compound_graph", "3" * 64),
            phase,
            TorchEngineDeviceOperations(),
        )

        # When: graph block composition calls the existing public SwiGLU forward operation
        result, cache = _forward_block(execution, residual, 0)
        complete_nonfinite_phase(phase, "graph compound test")

        # Then: the raw gate is retained and down projection consumes the sole compound output
        assert result is next_residual
        assert cache.swiglu.up_projection is up
        assert cache.swiglu.gate_projection is gate
        assert cache.gate_projection is gate
        assert not hasattr(cache, "silu")
        assert not hasattr(cache, "silu_gate")
        assert inputs == [normalized, normalized, cache.gated_activation]
        assert module._swiglu_forward_kernel.grids == [(1,)]
        assert module._silu_forward_kernel.grids == []
