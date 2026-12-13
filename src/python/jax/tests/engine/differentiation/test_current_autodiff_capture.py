"""CPU-only genuine JAX-generated cached capture."""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from runner.inspection.private_capture_test_support import private_capture_fixture

from engine.graph_test_support import LossIdentity
from kamerton_jax.configuration import ModelConfiguration
from kamerton_jax.engine._composed_graph_execution import _cached_graph_arrays
from kamerton_jax.engine._differentiable_graph import (
    GraphForwardArrays,
    PrimalInputs,
    complete_graph_forward_from_cache,
)
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.differentiation import _autodiff_capture as capture_module
from kamerton_jax.engine.differentiation._autodiff_capture import (
    CapturedAutodiffArrays,
    _zero_perturbations,
    compiled_cached_captured_jax_gradient,
)
from kamerton_jax.engine.differentiation._diagnostic_capture_arrays import (
    CAPTURE_SIGNAL_GROUPS,
    DiagnosticReverseArrays,
)
from kamerton_jax.engine.differentiation._differentiation_boundary import (
    DifferentiationRequest,
    array_inputs,
    prepare_differentiation,
)
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    _compiled_cached_jax_gradient,
)


def _bits(value: jax.Array) -> bytes:
    return np.asarray(value).tobytes()


def _assert_selected_signal_shapes(
    captured: CapturedAutodiffArrays,
    request: DifferentiationRequest,
    groups: tuple[str, ...],
) -> None:
    signals = captured.diagnostic_capture
    assert (signals.reverse.output_gradient is not None) == ("output_gradient" in groups)
    if signals.reverse.output_gradient is not None:
        assert signals.reverse.output_gradient.shape == captured.graph.output.shape
        assert signals.reverse.output_gradient.dtype == captured.graph.output.dtype
    assert (signals.per_sample_losses is not None) == ("per_sample_losses" in groups)
    if signals.per_sample_losses is not None:
        assert signals.per_sample_losses.shape == (request.workload.batch_size,)
        assert signals.per_sample_losses.dtype == jnp.float32
    for selected, values, width, count in (
        (
            "gated_activation_gradients",
            signals.reverse.gated_activation_gradients,
            request.model.intermediate_width,
            request.model.block_count,
        ),
        (
            "layer_activation_gradients",
            signals.reverse.layer_activation_gradients,
            request.model.model_width,
            request.model.block_count + 1,
        ),
    ):
        assert (values is not None) == (selected in groups)
        if values is not None:
            assert len(values) == count
            assert all(value.shape == (request.workload.batch_size, width) for value in values)
            assert all(value.dtype == captured.graph.output.dtype for value in values)


class WhenJaxGeneratedPullbacksRetainSelectedCotangents:
    @pytest.mark.parametrize(
        "output_bias", (pytest.param(False, id="no_bias"), pytest.param(True, id="bias"))
    )
    @pytest.mark.parametrize(
        "loss",
        (
            pytest.param("mean_squared_error", id="mse"),
            pytest.param("softmax_cross_entropy", id="cross_entropy"),
        ),
    )
    @pytest.mark.parametrize(
        "compute",
        (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16")),
    )
    @pytest.mark.parametrize(
        "groups",
        (
            pytest.param(CAPTURE_SIGNAL_GROUPS, id="all_groups"),
            pytest.param(("output_gradient",), id="output_only"),
            pytest.param(("layer_activation_gradients",), id="layers_only"),
            pytest.param(("gated_activation_gradients",), id="gated_only"),
            pytest.param(("per_sample_losses",), id="loss_rows_only"),
            pytest.param(("layer_activation_gradients", "output_gradient"), id="layers_and_output"),
        ),
    )
    def should_preserve_actual_autodiff_bytes_when_selected_signals_are_retained(
        self,
        monkeypatch: pytest.MonkeyPatch,
        loss: LossIdentity,
        compute: Literal["fp32", "bf16"],
        groups: tuple[str, ...],
        output_bias: bool,
    ) -> None:
        # Given: authenticated native arrays and the genuine ordinary complete-graph driver
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch, loss, compute, configuration_id="jax_grad", output_bias=output_bias
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        arrays = array_inputs(request)
        cached_graph = _cached_graph_arrays(request.activation_cache)
        dtype = request.activation_cache.input_tensor.descriptor.element_dtype
        baseline = _compiled_cached_jax_gradient(request.model, request.workload, dtype)(
            arrays[0], cached_graph, arrays[2]
        )
        expected_gradients, (expected_loss, expected_finite) = baseline

        # When: the single cached jax.grad capture driver returns same-run cotangents
        restored = compiled_cached_captured_jax_gradient(
            request.model, request.workload, dtype, groups
        )(arrays[0], cached_graph, arrays[2])

        # Then: primal, parameter, input, and selected diagnostic bytes match baseline exactly
        assert bool(np.asarray(expected_finite)) and bool(np.asarray(restored.finite))
        assert _bits(restored.loss) == _bits(expected_loss)
        assert tuple(_bits(value) for value in restored.parameter_gradients) == tuple(
            _bits(value) for value in expected_gradients[0]
        )
        assert _bits(restored.input_gradient) == _bits(expected_gradients[1])
        _assert_selected_signal_shapes(restored, request, groups)
        assert restored.loss.dtype == jnp.float32


class WhenDiagnosticProbePrimalsAreZero:
    @pytest.mark.parametrize(
        "compute", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
    )
    def should_preserve_signed_zero_when_probes_are_added_to_stored_activations(
        self, monkeypatch: pytest.MonkeyPatch, compute: Literal["fp32", "bf16"]
    ) -> None:
        # Given: the actual configured probes and stored positive/negative zero values
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch, compute=compute, configuration_id="jax_grad"
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        dtype = request.activation_cache.input_tensor.descriptor.element_dtype
        probes = _zero_perturbations(request.model, request.workload, dtype, ("output_gradient",))
        assert probes.output_gradient is not None
        values = jnp.asarray([[0.0, -0.0], [1.0, -1.0]], dtype=probes.output_gradient.dtype)

        # When: the capture's ordinary addition is compiled on the genuine CPU backend
        result = jax.jit(lambda array: array + probes.output_gradient)(values)

        # Then: every finite primal bit, including negative zero, is unchanged
        assert _bits(result) == _bits(values)
        assert bool(np.signbit(np.asarray(probes.output_gradient)).all())
        assert bool((np.asarray(probes.output_gradient) == 0).all())


class WhenCaptureDifferentiatesOneCompleteGraph:
    def should_trace_one_primal_when_selected_cotangents_are_returned_by_the_real_driver(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: authenticated arrays and the actual complete-graph definition
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch, configuration_id="jax_grad"
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        calls: list[GraphForwardArrays] = []

        def observed_forward(
            model: ModelConfiguration,
            route: GraphNumericRoute,
            primal_inputs: PrimalInputs,
            restored: GraphForwardArrays,
            *,
            diagnostic_perturbations: DiagnosticReverseArrays,
        ) -> GraphForwardArrays:
            graph = complete_graph_forward_from_cache(
                model,
                route,
                primal_inputs,
                restored,
                diagnostic_perturbations=diagnostic_perturbations,
            )
            calls.append(graph)
            return graph

        compiled_cached_captured_jax_gradient.cache_clear()
        monkeypatch.setattr(capture_module, "complete_graph_forward_from_cache", observed_forward)
        parameter_arrays, _input_array, target_array = array_inputs(request)
        cached_graph = _cached_graph_arrays(request.activation_cache)

        # When: the single cached whole-graph capture driver returns every diagnostic group
        captured = compiled_cached_captured_jax_gradient(
            request.model,
            request.workload,
            request.activation_cache.input_tensor.descriptor.element_dtype,
            CAPTURE_SIGNAL_GROUPS,
        )(parameter_arrays, cached_graph, target_array)
        captured.loss.block_until_ready()

        # Then: selected reverse outputs do not replay or segment the cached graph
        assert len(calls) == 1
        assert bool(np.asarray(captured.finite))
        _assert_selected_signal_shapes(captured, request, CAPTURE_SIGNAL_GROUPS)
