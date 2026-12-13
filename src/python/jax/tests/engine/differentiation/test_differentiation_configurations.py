"""Given/When/Then coverage for the single complete-graph JAX jax_grad configuration."""

from __future__ import annotations

from typing import cast

import jax
import numpy as np
import pytest
from kamerton_canonical.configuration import ConfigurationRecord

from engine.graph_test_support import (
    LossIdentity,
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_target,
    graph_workload,
    initialize_graph_for_test,
    require_rocm_anchor,
)
from kamerton_jax import kernels
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import plan_parameter_shapes
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine import (
    JAX_GRAD_ROUTE_DISCLOSURE,
    BackwardResult,
    ForwardResult,
    GraphBackwardError,
    GraphBackwardErrorCode,
    ParameterRegistry,
    backward_with_jax_grad,
    forward,
)
from kamerton_jax.engine._configuration import GraphSpecification
from kamerton_jax.engine._differentiable_graph import complete_graph_loss, graph_loss_from_forward
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.cache.activation_cache import _retained_views
from kamerton_jax.engine.differentiation import autodiff_configuration as autodiff_module
from kamerton_jax.engine.program_owner import owned_program


class WhenCompleteGraphGradientConfigurationsAuthenticateInputs:
    def should_disclose_actual_jax_grad_and_restored_cache_route_when_inspected(self) -> None:
        # Given: the single complete-graph differentiation disclosure constant
        expected = "jax_grad_with_custom_vjp_precision_boundaries_and_restored_cache_backward"

        # When: the API-local execution-scope disclosure is inspected
        observed = JAX_GRAD_ROUTE_DISCLOSURE

        # Then: it accurately reports jax.grad with custom_vjp boundaries and cache reuse
        assert observed == expected

    def should_report_invalid_intermediate_when_final_loss_remains_finite(self) -> None:
        # Given: finite graph inputs whose first RMS square overflows before recovering to zero
        configuration = graph_configuration()
        model = configuration.model_configuration
        workload = graph_workload(configuration)
        parameters = tuple(
            jax_backend.logical_array(
                jax_backend.admit_host_array(np.ones(descriptor.shape.dimensions, dtype=np.float32))
            )
            for descriptor in plan_parameter_shapes(model)
        )
        input_tensor = jax_backend.logical_array(
            jax_backend.admit_host_array(np.full((2, 3), 1.0e20, dtype=np.float32))
        )
        target = jax_backend.logical_array(
            jax_backend.admit_host_array(np.zeros((2, 2), dtype=np.float32))
        )

        # When: the pure complete graph aggregates its existing kernel-defined checks
        route = GraphNumericRoute(ElementDataType.FP32)
        result = complete_graph_loss(
            GraphSpecification(model, workload),
            route,
            parameters,
            input_tensor,
            target,
        )
        result.loss.block_until_ready()
        compiled_result = jax.jit(
            lambda graph, target_array: graph_loss_from_forward(
                workload, route, graph, target_array
            )
        )(result.graph, target)

        # Then: a finite final loss cannot hide the nonfinite private RMS statistic
        assert np.isfinite(np.asarray(result.loss)).item()
        assert not bool(np.asarray(result.finite).item())
        np.testing.assert_array_equal(compiled_result.loss, result.loss)
        assert not bool(np.asarray(compiled_result.finite).item())

    def should_refuse_before_derivation_when_configuration_is_forged(self) -> None:
        # Given: an incomplete exact-type configuration and foreign later arguments
        configuration = object.__new__(ConfigurationRecord)

        # When: jax_grad authenticates its complete graph request
        with pytest.raises(GraphBackwardError) as captured:
            backward_with_jax_grad(
                configuration,
                cast(ParameterRegistry, object()),
                cast(ForwardResult, object()),
                cast(TensorView, object()),
            )

        # Then: the shared typed refusal precedes any framework derivation
        assert captured.value.code is GraphBackwardErrorCode.INVALID_CONFIGURATION


@pytest.mark.rocm
class WhenCompleteGraphGradientConfigurationsRunOnRocm:
    @pytest.mark.parametrize(
        ("loss_identity", "output_bias"),
        (
            pytest.param("mean_squared_error", False, id="mse_biasless"),
            pytest.param("mean_squared_error", True, id="mse_biased"),
            pytest.param("softmax_cross_entropy", False, id="softmax_biasless"),
            pytest.param("softmax_cross_entropy", True, id="softmax_biased"),
        ),
    )
    def should_publish_complete_fresh_registry_when_full_graph_is_differentiated(
        self,
        loss_identity: LossIdentity,
        output_bias: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: synthetic asymmetric tensors covering every loss/bias branch
        anchor = require_rocm_anchor()
        configuration = graph_configuration(
            output_bias=output_bias,
            loss_identity=loss_identity,
        )
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity=f"differentiate_{loss_identity}_{int(output_bias)}",
        )
        target = graph_target(loss_identity, anchor)
        borrowed = (
            *(entry.tensor_view for entry in registry),
            *_retained_views(forward_result.activation_cache),
            target,
        )

        status_shapes: list[tuple[int, ...]] = []
        device_get = jax.device_get

        def read_status(value: jax.Array) -> object:
            status_shapes.append(value.shape)
            return device_get(value)

        # When: the single jax_grad route differentiates the complete graph
        with monkeypatch.context() as context:
            context.setattr(jax, "device_get", read_status)
            result = backward_with_jax_grad(configuration, registry, forward_result, target)

        # Then: all gradients meet the ownership and one-use contract, without an accuracy claim
        assert status_shapes == [(), (len(registry) + 2,)]
        assert_complete_backward(result, registry, borrowed)
        assert jax_backend.device_identity(result.input_gradient) == ("kDLROCM", 0)
        gradient_names = tuple(entry.name.canonical_name for entry in result.gradient_registry)
        assert ("output_projection.bias" in gradient_names) is output_bias
        if output_bias:
            bias_gradient = result.gradient_registry["output_projection.bias"].tensor_view
            assert np.any(np.asarray(jax_backend.copy_to_host(bias_gradient)) != 0.0)
        with pytest.raises(kernels.KernelError) as replay:
            backward_with_jax_grad(configuration, registry, forward_result, target)
        assert replay.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_preserve_cache_authority_when_jax_derivation_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid request and an injected jax.grad execution failure
        anchor = require_rocm_anchor()
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, anchor)
        input_tensor = graph_input(anchor)
        forward_result = forward(
            configuration,
            registry,
            input_tensor,
            batch_identity="failed_derivation_retry",
        )
        target = graph_target("mean_squared_error", anchor)

        def failed_derivation(*_arguments: object) -> object:
            raise RuntimeError("injected full-graph derivation failure")

        # When: jax.grad fails before publication and retries cleanly on the same cache
        with monkeypatch.context() as context:
            context.setattr(
                autodiff_module,
                "_compiled_cached_jax_gradient",
                owned_program(lambda _model, _workload, _dtype: failed_derivation),
            )
            with pytest.raises(kernels.KernelError) as captured:
                backward_with_jax_grad(configuration, registry, forward_result, target)
        retry = backward_with_jax_grad(
            configuration,
            registry,
            forward_result,
            target,
        )

        # Then: failure is typed, the original cache retries, and success consumes it once
        assert captured.value.code is kernels.KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert "injected full-graph derivation failure" in str(captured.value)
        assert type(retry) is BackwardResult
        with pytest.raises(kernels.KernelError) as replay:
            backward_with_jax_grad(
                configuration,
                registry,
                forward_result,
                target,
            )
        assert replay.value.code is kernels.KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_preserve_cache_authority_when_nonfinite_device_status_fails(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one valid request and an injected false aggregate device status
        anchor = require_rocm_anchor()
        configuration = graph_configuration()
        registry = initialize_graph_for_test(configuration, anchor)
        forward_result = forward(
            configuration,
            registry,
            graph_input(anchor),
            batch_identity="failed_nonfinite_status_retry",
        )
        target = graph_target("mean_squared_error", anchor)
        target_array = jax_backend.logical_array(target)
        false_status = target_array[0, 0] != target_array[0, 0]

        def failed_status(
            parameters: tuple[object, ...],
            _graph: object,
            target_value: object,
        ) -> object:
            return (parameters, target_value), (target_value, false_status)

        # When: non-finite status refuses and a clean call retries the same cache
        with monkeypatch.context() as context:
            context.setattr(
                autodiff_module,
                "_compiled_cached_jax_gradient",
                owned_program(lambda _model, _workload, _dtype: failed_status),
            )
            with pytest.raises(kernels.KernelError) as captured:
                backward_with_jax_grad(configuration, registry, forward_result, target)
        retry = backward_with_jax_grad(
            configuration,
            registry,
            forward_result,
            target,
        )

        # Then: the typed non-finite refusal published nothing and consumed no cache authority
        assert captured.value.code is kernels.KernelErrorCode.NONFINITE
        assert type(retry) is BackwardResult
