"""Native JAX bulk-snapshot evidence for diagnostics.inspect."""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import jax
import numpy as np
import pytest
from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_python_shared.diagnostics.raw import (
    DiagnosticError,
    DiagnosticEvidenceDisposition,
)

from kamerton_jax import _internal
from kamerton_jax.configuration import WorkloadConfiguration
from kamerton_jax.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_jax.diagnostics import (
    inspect,
)
from kamerton_jax.engine import forward
from kamerton_jax.engine._composed_graph_execution import _cached_graph_arrays
from kamerton_jax.engine.differentiation._autodiff_capture import (
    compiled_cached_captured_jax_gradient,
)
from kamerton_jax.runner import (
    DiagnosticRuntimeEvidence,
    capture_diagnostic_inspection_request,
)
from kamerton_jax.runner.inspection.diagnostic_snapshot import _capture_layer_gradients
from runner.graph.test_current_ordinary_graph import _standing


@pytest.mark.rocm
class WhenPhysicalJaxGraphEvidenceIsCaptured:
    def should_bulk_copy_once_per_tensor_when_inspection_boundary_runs(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one authenticated full graph and a counted bulk-transfer adapter
        configuration = graph_configuration()
        anchor = require_rocm_anchor()
        parameters = initialize_graph_for_test(configuration, anchor)
        result = forward(
            configuration,
            parameters,
            graph_input(anchor),
            batch_identity="diagnostic-native",
        )
        original = _internal.jax_backend.copy_to_host
        captured_ids: list[TensorView] = []

        def counted_copy(view: TensorView) -> object:
            captured_ids.append(view)
            return original(view)

        monkeypatch.setattr(_internal.jax_backend, "copy_to_host", counted_copy)

        # When: runner captures device evidence and diagnostics evaluates only host snapshots
        request = capture_diagnostic_inspection_request(
            configuration,
            parameters,
            DiagnosticRuntimeEvidence(
                "diagnostic-native",
                activation_cache=result.activation_cache,
            ),
        )
        transfer_count = len(captured_ids)
        report = inspect(request)

        # Then: every parameter/cache signal crossed once and inspect caused no extra transfer
        expected_cache_tensors = configuration.model_configuration.block_count * 3 + 1
        assert transfer_count == len(parameters) + expected_cache_tensors
        assert len(captured_ids) == transfer_count
        assert len({id(view) for view in captured_ids}) == transfer_count
        assert any(
            metric.disposition is DiagnosticEvidenceDisposition.OBSERVED
            for metric in report.metrics
        )
        assert report.configuration_sha256 == request.engine_snapshot.configuration_sha256


class WhenCurrentDiagnosticsUseHostStandingStorage:
    @pytest.mark.parametrize(
        "batch_size",
        (pytest.param(1, id="one_row"), pytest.param(3, id="three_rows")),
    )
    def should_capture_workload_bound_signals_when_model_has_no_batch_fields(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int
    ) -> None:
        # Given: real graph owners on CPU storage standing for the physical ROCm adapter
        backend = _internal.jax_backend
        monkeypatch.setattr(backend, "is_rocm_device", lambda _view: True)
        configuration = replace(
            graph_configuration(),
            workload_configuration=WorkloadConfiguration(
                batch_size=batch_size, loss_identity="mean_squared_error"
            ),
        )
        anchor = backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)
        input_view = backend.admit_host_array_on_device(
            np.ones((batch_size, 3), dtype=np.float32), anchor
        )
        produced = forward(configuration, parameters, input_view, batch_identity="current_inspect")

        # When: the runner captures the workload-bound cache and inspect evaluates the snapshot
        request = capture_diagnostic_inspection_request(
            configuration,
            parameters,
            DiagnosticRuntimeEvidence(
                "current_inspect", activation_cache=produced.activation_cache
            ),
        )
        report = inspect(request)

        # Then: current invocation dimensions authenticate observed activation metrics
        observed = tuple(
            metric
            for metric in report.metrics
            if metric.disposition is DiagnosticEvidenceDisposition.OBSERVED
        )
        assert observed
        assert report.configuration_sha256 == request.engine_snapshot.configuration_sha256

    def should_keep_runtime_metrics_unavailable_when_only_parameters_have_authority(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a batch-free initialization configuration and exact owned parameters
        backend = _internal.jax_backend
        monkeypatch.setattr(backend, "is_rocm_device", lambda _view: True)
        configuration = replace(graph_configuration(), workload_configuration=None)
        anchor = backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)

        # When: parameter-only inspection borrows no invocation signal
        report = inspect(capture_diagnostic_inspection_request(configuration, parameters))

        # Then: missing runtime evidence is explicit rather than an invented zero batch
        assert any(
            metric.disposition is DiagnosticEvidenceDisposition.NO_EVIDENCE
            for metric in report.metrics
        )


class WhenCurrentFinalLayerKeepsSeparateGradientEvidence:
    @pytest.mark.parametrize(
        "role",
        (
            pytest.param("aligned_final", id="aligned_final"),
            pytest.param("output_gradient", id="output_gradient"),
        ),
    )
    def should_refuse_when_supplied_signal_uses_the_other_final_port_shape(
        self,
        monkeypatch: pytest.MonkeyPatch,
        role: str,
    ) -> None:
        # Given: complete layer coverage with the old conflated final extent,
        # or an output port incorrectly carrying the aligned normalized extent
        _standing(monkeypatch)
        backend = _internal.jax_backend
        configuration = graph_configuration()
        ordinary = backend.admit_host_array(np.zeros((2, 4), dtype=np.float32))
        output = backend.admit_host_array(np.zeros((2, 2), dtype=np.float32))
        evidence = DiagnosticRuntimeEvidence(
            "wrong_final_extent",
            layer_activation_gradients=(ordinary, ordinary, output)
            if role == "aligned_final"
            else None,
            output_gradient=ordinary if role == "output_gradient" else None,
        )

        # When: the capture owner reads the explicitly supplied final ports
        # Then: malformed shapes raise DiagnosticError rather than successful NoEvidence
        with pytest.raises(DiagnosticError, match="shape differs"):
            _capture_layer_gradients(configuration, evidence, ())

    @pytest.mark.parametrize(
        "compute",
        (
            pytest.param("fp32", id="fp32"),
            pytest.param("bf16", id="bf16"),
        ),
    )
    @pytest.mark.parametrize(
        "groups",
        (
            pytest.param(("layer_activation_gradients",), id="layer_activation_gradients"),
            pytest.param(("output_gradient",), id="output_gradient"),
            pytest.param(
                ("layer_activation_gradients", "output_gradient"),
                id="layer_activation_gradients-output_gradient",
            ),
        ),
    )
    def should_preserve_final_pseudo_layer_metric_when_same_run_capture_has_aligned_gradient(
        self,
        monkeypatch: pytest.MonkeyPatch,
        compute: Literal["fp32", "bf16"],
        groups: tuple[str, ...],
    ) -> None:
        # Given: a real non-square graph and selected signals from its actual custom VJP
        _standing(monkeypatch)
        backend = _internal.jax_backend
        configuration = graph_configuration(compute_dtype=compute)
        anchor = backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)
        inputs = graph_input(anchor)
        produced = forward(configuration, parameters, inputs, batch_identity="same_run_final_ports")
        workload = configuration.workload_configuration
        assert workload is not None
        target = backend.logical_array(backend.admit_host_array(np.zeros((2, 2), dtype=np.float32)))
        raw = compiled_cached_captured_jax_gradient(
            configuration.model_configuration,
            workload,
            ElementDataType.FP32 if compute == "fp32" else ElementDataType.BF16,
            groups,
        )(
            tuple(backend.logical_array(item.tensor_view) for item in parameters),
            _cached_graph_arrays(produced.activation_cache),
            target,
        )
        capture = raw.diagnostic_capture
        assert capture is not None

        def view(array: jax.Array) -> TensorView:
            return backend.admit_array(array, NormalizedLayoutTransform.identity(array.ndim))

        layer_values, output_value = (
            capture.reverse.layer_activation_gradients,
            capture.reverse.output_gradient,
        )
        evidence = DiagnosticRuntimeEvidence(
            "same_run_final_ports",
            activation_cache=produced.activation_cache,
            layer_activation_gradients=None
            if layer_values is None
            else tuple(view(item) for item in layer_values),
            output_gradient=None if output_value is None else view(output_value),
        )

        # When: the host inspection consumes only selected immutable same-run values
        request = capture_diagnostic_inspection_request(configuration, parameters, evidence)
        report = inspect(request)
        gradients = tuple(
            item
            for item in report.metrics
            if item.field.field_id.endswith("gradient_norm")
            and item.subject_id.level.value == "per_layer"
        )

        # Then: aligned [B,D] does not fabricate the final inherited [B,O] gradient metric
        assert len(gradients) == configuration.model_configuration.block_count + 1
        assert (gradients[-1].disposition is DiagnosticEvidenceDisposition.OBSERVED) == (
            "output_gradient" in groups
        )
        assert all(
            (item.disposition is DiagnosticEvidenceDisposition.OBSERVED)
            == ("layer_activation_gradients" in groups)
            for item in gradients[:-1]
        )
