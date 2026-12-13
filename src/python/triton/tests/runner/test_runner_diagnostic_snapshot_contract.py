"""Given/When/Then contracts for the one-shot diagnostic snapshot capture on CPU fakes.

``capture_diagnostic_inspection_request`` reauthenticates the configuration and registry, copies
every parameter once, optionally captures one forward/backward execution's evidence (activation
cache signals, parameter gradients, activation gradients, per-sample losses) and binds everything
under one snapshot identity. The graph kernels are the CPU fakes of
tests/engine/graph/engine_graph_test_support.py; the fixture graph has batch 2, model width 4,
intermediate width 5, two blocks and output width 2. Each test fixes one captured value or one
refusal.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticEvidenceDisposition,
    DiagnosticLayerSignal,
    DiagnosticNeuronSignal,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.data_type import TensorView
from kamerton_triton.diagnostics import inspect
from kamerton_triton.engine import ForwardResult, ParameterRegistry, backward, forward
from kamerton_triton.runner.diagnostic_snapshot import (
    DiagnosticRuntimeEvidence,
    capture_diagnostic_inspection_request,
)
from tests.engine.graph.engine_graph_test_support import (
    BATCH,
    admit,
    graph_input,
    graph_parameters,
    graph_target,
    host_values,
    install_graph_boundary,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


@dataclass(frozen=True, slots=True)
class _Graph:
    configuration: AdmittedConfiguration
    parameters: ParameterRegistry
    result: ForwardResult


def _graph(monkeypatch: pytest.MonkeyPatch) -> _Graph:
    install_graph_boundary(monkeypatch)
    configuration = admitted_graph_configuration()
    parameters = graph_parameters(configuration)
    result = forward(configuration, parameters, graph_input(configuration), batch_identity=BATCH)
    return _Graph(configuration, parameters, result)


def _matrix(rows: int, columns: int, base: float) -> TensorView:
    values = [base + index / 16 for index in range(rows * columns)]
    return admit(torch.tensor(values, dtype=torch.float32).reshape(rows, columns))


def _complete_evidence(graph: _Graph) -> DiagnosticRuntimeEvidence:
    second = forward(
        graph.configuration,
        graph.parameters,
        graph_input(graph.configuration),
        batch_identity=BATCH,
    )
    gradients = backward(
        graph.configuration, graph.parameters, second, graph_target(graph.configuration)
    )
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        (_matrix(2, 5, 0.5), _matrix(2, 5, -0.5)),
        (_matrix(2, 4, 1.0), _matrix(2, 4, -1.0), _matrix(2, 2, 2.0)),
        gradients.gradient_registry,
        admit(torch.tensor([0.25, 0.75], dtype=torch.float32)),
    )


class WhenOnlyParametersAreCaptured:
    def should_copy_every_parameter_and_no_runtime_signal(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one authenticated registry and no runtime evidence
        graph = _graph(monkeypatch)

        # When: the inspection request is captured twice
        first = capture_diagnostic_inspection_request(graph.configuration, graph.parameters)
        second = capture_diagnostic_inspection_request(graph.configuration, graph.parameters)

        # Then: each parameter is copied exactly, no runtime signal exists, the identity is stable
        snapshot = first.engine_snapshot
        count = len(graph.parameters)
        copied = [snapshot.parameter(index) for index in range(count)]
        assert [None if value is None else value.values for value in copied] == [
            tuple(host_values(entry.tensor_view)) for entry in graph.parameters
        ]
        assert [snapshot.parameter_gradient(index) for index in range(count)] == [None] * count
        assert (snapshot.parameter(count), snapshot.per_sample_losses()) == (None, None)
        assert snapshot.layer_signal(0, DiagnosticLayerSignal.ACTIVATION) is None
        assert snapshot.snapshot_identity_sha256 == second.engine_snapshot.snapshot_identity_sha256
        report = inspect(first)
        observed_weight_norms = tuple(
            metric
            for metric in report.metrics
            if metric.field.field_id.endswith(".weight_norm")
            and metric.disposition is DiagnosticEvidenceDisposition.OBSERVED
        )
        assert len(observed_weight_norms) == graph.configuration.model_configuration.block_count + 1


class WhenRuntimeEvidenceIsCaptured:
    def should_copy_the_cache_signals_of_every_block_and_the_final_normalization(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the activation cache of one matching forward execution
        graph = _graph(monkeypatch)
        evidence = DiagnosticRuntimeEvidence(BATCH, graph.result.activation_cache)

        # When: the inspection request is captured with that evidence
        snapshot = capture_diagnostic_inspection_request(
            graph.configuration, graph.parameters, evidence
        ).engine_snapshot

        # Then: every block's activation and gate signals and every layer activation are copied
        blocks = graph.result.activation_cache.blocks
        for block_number, block in enumerate(blocks):
            activation = snapshot.neuron_signal(block_number, DiagnosticNeuronSignal.ACTIVATION)
            gate = snapshot.neuron_signal(block_number, DiagnosticNeuronSignal.GATE_PREACTIVATION)
            layer = snapshot.layer_signal(block_number, DiagnosticLayerSignal.ACTIVATION)
            assert activation is not None and gate is not None and layer is not None
            assert activation.values.values == tuple(host_values(block.gated_activation))
            assert (gate.row_count, gate.column_count) == (2, 5)
            assert layer.values.values == tuple(host_values(block.next_residual_stream))
        final = snapshot.layer_signal(len(blocks), DiagnosticLayerSignal.ACTIVATION)
        normalized = graph.result.activation_cache.final_normalization.normalized
        assert final is not None and final.values.values == tuple(host_values(normalized))

    def should_copy_gradients_losses_and_activation_gradients_under_a_new_identity(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: complete forward/backward evidence of the same generation and batch
        graph = _graph(monkeypatch)
        evidence = _complete_evidence(graph)
        bare = capture_diagnostic_inspection_request(graph.configuration, graph.parameters)

        # When: the inspection request is captured with it
        snapshot = capture_diagnostic_inspection_request(
            graph.configuration, graph.parameters, evidence
        ).engine_snapshot

        # Then: gradients, losses and activation gradients are copied and bound to a new identity
        registry = evidence.parameter_gradients
        assert registry is not None
        copied = [snapshot.parameter_gradient(index) for index in range(len(registry))]
        losses = snapshot.per_sample_losses()
        assert [None if value is None else value.values for value in copied] == [
            tuple(host_values(entry.tensor_view)) for entry in registry
        ]
        assert losses is not None and losses.values == (0.25, 0.75)
        gradient = snapshot.neuron_signal(1, DiagnosticNeuronSignal.GRADIENT)
        output = snapshot.layer_signal(2, DiagnosticLayerSignal.ACTIVATION_GRADIENT)
        assert gradient is not None and gradient.values.values[0] == -0.5
        assert output is not None and (output.row_count, output.column_count) == (2, 2)
        assert snapshot.snapshot_identity_sha256 != bare.engine_snapshot.snapshot_identity_sha256


def _without_cache(_graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(BATCH, per_sample_losses=admit(torch.zeros((2,))))


def _gated_count(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH, graph.result.activation_cache, gated_activation_gradients=(_matrix(2, 5, 0.0),)
    )


def _gated_shape(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        gated_activation_gradients=(_matrix(2, 5, 0.0), _matrix(2, 4, 0.0)),
    )


def _layer_count(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        layer_activation_gradients=(_matrix(2, 4, 0.0), _matrix(2, 4, 0.0)),
    )


def _layer_shape(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        layer_activation_gradients=(_matrix(2, 4, 0.0), _matrix(2, 4, 0.0), _matrix(2, 4, 0.0)),
    )


def _losses_count(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH, graph.result.activation_cache, per_sample_losses=admit(torch.zeros((3,)))
    )


def _rank_one_gradient(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        gated_activation_gradients=(admit(torch.zeros((10,))), admit(torch.zeros((10,)))),
    )


def _integer_losses(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        per_sample_losses=admit(torch.zeros((2,), dtype=torch.uint32)),
    )


def _foreign_generation(graph: _Graph) -> DiagnosticRuntimeEvidence:
    return DiagnosticRuntimeEvidence(
        BATCH,
        graph.result.activation_cache,
        parameter_gradients=graph.parameters,  # type: ignore[arg-type]  # negative control: a parameter registry is not a gradient registry
    )


class WhenRuntimeEvidenceIsRefused:
    @pytest.mark.parametrize(
        ("build", "message"),
        (
            pytest.param(
                _without_cache,
                "diagnostic backward evidence requires its activation snapshot",
                id="losses-without-activation-cache",
            ),
            pytest.param(
                _gated_count,
                "diagnostic neuron-gradient inventory is incomplete",
                id="one-block-gradient-missing",
            ),
            pytest.param(
                _gated_shape,
                "diagnostic neuron gradient shape disagrees with configuration",
                id="neuron-gradient-width",
            ),
            pytest.param(
                _layer_count,
                "diagnostic layer-gradient inventory is incomplete",
                id="output-layer-gradient-missing",
            ),
            pytest.param(
                _layer_shape,
                "diagnostic layer gradient shape disagrees with configuration",
                id="output-layer-gradient-width",
            ),
            pytest.param(
                _losses_count,
                "diagnostic per-sample losses disagree with configured batch",
                id="three-losses-for-batch-two",
            ),
            pytest.param(
                _rank_one_gradient,
                "diagnostic matrix evidence must have rank two",
                id="rank-one-gradient",
            ),
            pytest.param(
                _integer_losses,
                "diagnostic tensors require fp32 or bf16 storage",
                id="uint32-losses",
            ),
            pytest.param(
                _foreign_generation,
                "diagnostic gradients belong to another graph generation",
                id="parameters-as-gradients",
            ),
        ),
    )
    def should_refuse_the_capture_with_the_violated_rule(
        self,
        monkeypatch: pytest.MonkeyPatch,
        build: Callable[[_Graph], DiagnosticRuntimeEvidence],
        message: str,
    ) -> None:
        # Given: one matching forward execution and evidence that breaks one capture rule
        graph = _graph(monkeypatch)
        evidence = build(graph)

        # When: the inspection request is captured with that evidence
        with pytest.raises(DiagnosticError) as refused:
            capture_diagnostic_inspection_request(graph.configuration, graph.parameters, evidence)

        # Then: the exact capture rule is named
        assert str(refused.value) == message

    def should_refuse_a_configuration_that_is_not_admitted(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an authenticated registry and a value that is not an admitted configuration
        graph = _graph(monkeypatch)

        # When: the request is captured for it
        with pytest.raises(DiagnosticError) as refused:
            capture_diagnostic_inspection_request(object(), graph.parameters)  # type: ignore[arg-type]  # negative control: exactness is checked at run time

        # Then: the snapshot authority is refused before any tensor is copied
        assert str(refused.value) == "diagnostic engine snapshot authority is invalid"

    def should_refuse_a_failing_bulk_transfer(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: a backend whose storage reinterpretation fails during the copy
        graph = _graph(monkeypatch)

        def failing(*_arguments: object) -> torch.Tensor:
            raise RuntimeError("synthetic transfer failure")

        monkeypatch.setattr(torch_backend, "unsigned_storage_view", failing)

        # When: the request is captured
        with pytest.raises(DiagnosticError) as refused:
            capture_diagnostic_inspection_request(graph.configuration, graph.parameters)

        # Then: the transfer failure is typed and keeps its cause
        assert str(refused.value) == "diagnostic bulk snapshot transfer failed"
        assert str(refused.value.__cause__) == "synthetic transfer failure"
