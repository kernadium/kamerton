"""Given/When/Then coverage for complete python_jax JAX graph forward."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import replace
from typing import Never, cast

import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord
from kamerton_python_test_support.graph_operations import (
    trace_operations,
)

from engine.graph_test_support import (
    graph_configuration,
    graph_input,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.data_type import TensorView
from kamerton_jax.engine import (
    ForwardResult,
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterRegistry,
    forward,
)

_GRAPH_OPERATIONS = (
    "dtype_conversion",
    "matrix_multiplication",
    "rms_norm_forward",
    "swiglu_forward",
    "residual_forward",
    "dense_forward",
)


def _trace_graph_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    return trace_operations(monkeypatch, kernels, _GRAPH_OPERATIONS)


class WhenGraphOperationTracingWrapsTheNativeCallable:
    def should_retain_arguments_and_return_identity_when_the_native_call_is_observed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: a native kernel seam with a distinct return object and recorded input arguments.
        result = object()
        argument = object()
        observed: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def native_call(*arguments: object, **keywords: object) -> object:
            observed.append((arguments, keywords))
            return result

        monkeypatch.setattr(kernels, "matrix_multiplication", native_call)
        calls = _trace_graph_operations(monkeypatch)

        # When: the original operation tracer forwards one native invocation unchanged.
        traced = cast(Callable[..., object], kernels.matrix_multiplication)
        returned = traced(argument, scope="retained_scope")

        # Then: the trace names the actual seam without changing its inputs or output identity.
        assert returned is result
        assert calls == ["matrix_multiplication"]
        assert observed == [((argument,), {"scope": "retained_scope"})]


class WhenGraphForwardAuthenticatesItsHostBoundary:
    def should_refuse_configuration_when_the_exact_record_is_forged(self) -> None:
        # Given: an incomplete exact-type configuration and foreign later arguments
        configuration = object.__new__(ConfigurationRecord)

        # When: graph forward authenticates the host boundary in dependency order
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="batch_valid",
            )

        # Then: no parameter or device operation precedes configuration authentication
        assert captured.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION
        assert str(captured.value) == "engine.forward could not reauthenticate the configuration"

    def should_refuse_execution_route_when_compute_and_storage_dtypes_differ(self) -> None:
        # Given: a valid graph configuration whose compute and storage modes disagree
        base = graph_configuration(compute_dtype="bf16")
        configuration = replace(
            base,
            execution_configuration=replace(
                base.execution_configuration,
                storage_dtype="fp32",
            ),
        )

        # When: forward resolves its complete execution tuple
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="batch_valid",
            )

        # Then: no silent dtype substitution is permitted
        assert captured.value.code is GraphForwardErrorCode.UNSUPPORTED_EXECUTION_ROUTE
        assert (
            str(captured.value)
            == "engine.forward does not implement the requested graph execution route"
        )

    def should_refuse_batch_identity_when_it_is_not_bounded_canonical_ascii(self) -> None:
        # Given: a valid graph and an invalid invocation identity
        configuration = graph_configuration()

        # When: forward checks identity before borrowing a registry
        with pytest.raises(GraphForwardError) as captured:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="bad identity",
            )

        # Then: the dedicated identity refusal is stable
        assert captured.value.code is GraphForwardErrorCode.INVALID_BATCH_IDENTITY


@pytest.mark.rocm
class WhenTheCompleteGraphRunsForwardOnRocm:
    @pytest.mark.parametrize("output_bias", (False, True), ids=("biasless", "biased"))
    def should_preserve_graph_structure_when_every_operator_runs_in_order(
        self,
        output_bias: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a synthetic non-square two-block graph, used only for structural controls
        anchor = require_rocm_anchor()
        configuration = graph_configuration(output_bias=output_bias)
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        calls = _trace_graph_operations(monkeypatch)

        # When: python_jax executes the complete graph on the physical ROCm device
        result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity="batch_forward",
        )

        # Then: finite stores, single-compiled-graph execution, cache structure, and fresh input
        actual = np.asarray(jax_backend.copy_to_host(result.output))
        assert np.isfinite(actual).all()
        assert actual.shape == (2, 2)
        assert calls == ["dtype_conversion"]
        activation_cache = result.activation_cache
        assert activation_cache.output is result.output
        assert activation_cache.parameter_generation_id == registry.parameter_generation_id
        assert activation_cache.batch_identity == "batch_forward"
        assert len(activation_cache.blocks) == 2
        assert len(activation_cache.entries) == 3
        assert activation_cache.input_tensor.descriptor.storage_identity != (
            input_tensor.descriptor.storage_identity
        )
        for block_number, block in enumerate(activation_cache.blocks):
            assert block.block_number == block_number
            assert block.gate_projection.descriptor.shape_dimensions == (2, 5)
            assert block.next_residual_stream.descriptor.shape_dimensions == (2, 4)
        assert jax_backend.device_identity(result.output) == ("kDLROCM", 0)

    def should_publish_nothing_when_a_late_graph_kernel_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a valid graph whose composed forward execution is injected to fail
        anchor = require_rocm_anchor()
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)

        def fail_composed_forward(*_arguments: object, **_keywords: object) -> Never:
            raise kernels.KernelError(
                kernels.KernelErrorCode.KERNEL_EXECUTION_FAILED,
                "injected composed forward failure",
            )

        monkeypatch.setattr(
            importlib.import_module("kamerton_jax.engine.forward"),
            "execute_composed_forward",
            fail_composed_forward,
        )
        published: ForwardResult | None = None

        # When: the compiled graph forward fails before cache publication
        with pytest.raises(kernels.KernelError) as captured:
            published = forward(
                configuration,
                registry,
                input_tensor,
                batch_identity="batch_failure",
            )

        # Then: the kernel failure escapes and no result/cache is outwardly published
        assert captured.value.code is kernels.KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert published is None
