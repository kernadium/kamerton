"""Current workload ownership, graph lifecycle, and specialization host controls."""

from dataclasses import replace
from typing import cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from engine.graph_test_support import (
    assert_complete_backward,
    graph_configuration,
    graph_input,
    graph_target,
    initialize_graph_for_test,
)
from kamerton_jax._internal import jax_backend
from kamerton_jax.configuration import WorkloadConfiguration, plan_parameter_shapes
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.engine import (
    ForwardResult,
    GraphBackwardError,
    GraphBackwardErrorCode,
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterRegistry,
    backward,
    backward_with_jax_grad,
    forward,
)
from kamerton_jax.engine._composed_graph_execution import _cached_graph_arrays
from kamerton_jax.engine._differentiable_graph import complete_graph_forward
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine.cache.activation_cache import _retained_views
from kamerton_jax.engine.differentiation import autodiff_configuration as autodiff_module
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    _compiled_cached_jax_gradient,
)
from kamerton_jax.kernels import KernelError, KernelErrorCode


def test_should_lower_real_cached_jax_grad_reverse_when_bfloat16_is_selected() -> None:
    # Given: synthetic structural arrays only, not an accuracy or physical claim.
    configuration = graph_configuration(compute_dtype="bf16")
    model = configuration.model_configuration
    workload = WorkloadConfiguration(batch_size=2, loss_identity="mean_squared_error")
    route = GraphNumericRoute(ElementDataType.BF16)
    parameters = tuple(
        jnp.zeros(item.shape.dimensions, dtype=jnp.float32) for item in plan_parameter_shapes(model)
    )
    inputs = jnp.zeros((2, model.input_width), dtype=jnp.bfloat16)
    target = jnp.zeros((2, model.output_width), dtype=jnp.float32)
    graph = jax.eval_shape(
        lambda master, source: complete_graph_forward(model, route, master, source),
        parameters,
        inputs,
    )
    # When: public JAX lowering traces the cached jax.grad backward entry without execution.
    function = _compiled_cached_jax_gradient(model, workload, ElementDataType.BF16)
    lowered = function.lower(parameters, graph, target)
    # Then: reverse matrix algebra and FP32-master/BF16-input gradient stores are present.
    assert "stablehlo.dot_general" in lowered.as_text()
    gradients_info, _aux_info = lowered.out_info
    parameter_gradients_info, input_gradient_info = gradients_info
    assert input_gradient_info.dtype == jnp.dtype("bfloat16")
    assert all(item.dtype == jnp.dtype("float32") for item in parameter_gradients_info)


class WhenTheGraphRequiresCurrentWorkloadAuthority:
    def should_refuse_forward_when_workload_is_null_before_registry_or_device_use(self) -> None:
        # Given: a valid batch-free configuration and foreign later arguments
        configuration = replace(graph_configuration(), workload_configuration=None)

        # When: forward authenticates its configuration before touching a registry
        with pytest.raises(
            GraphForwardError, match=r"^engine\.forward could not reauthenticate the configuration$"
        ) as refusal:
            forward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(TensorView, object()),
                batch_identity="workload_null",
            )

        # Then: a current null workload cannot be interpreted as old model batch fields
        assert refusal.value.code is GraphForwardErrorCode.INVALID_CONFIGURATION

    @pytest.mark.parametrize(
        "null_workload",
        (pytest.param(True, id="null_workload"), pytest.param(False, id="null_loss")),
    )
    def should_refuse_backward_when_workload_has_no_loss_before_borrowing_cache(
        self, null_workload: bool
    ) -> None:
        # Given: either no workload or a prediction-only workload
        configuration = replace(
            graph_configuration(),
            workload_configuration=(
                None if null_workload else WorkloadConfiguration(batch_size=2, loss_identity=None)
            ),
        )

        # When: backward authenticates its workload before any other argument
        with pytest.raises(
            GraphBackwardError,
            match=r"^engine\.backward could not reauthenticate the configuration$",
        ) as refusal:
            backward(
                configuration,
                cast(ParameterRegistry, object()),
                cast(ForwardResult, object()),
                cast(TensorView, object()),
            )

        # Then: the configured loss is mandatory, never an implicit softmax fallback
        assert refusal.value.code is GraphBackwardErrorCode.INVALID_CONFIGURATION


class WhenCurrentGraphLifecycleUsesHostStandingStorage:
    def should_check_retained_output_in_the_compiled_backward_without_consuming_a_failed_cache(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: an actual retained cache and a packaging interval in which checks cannot dispatch.
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = graph_configuration(compute_dtype="bf16")
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)
        produced = forward(
            configuration, parameters, graph_input(anchor), batch_identity="retained_output_status"
        )
        target = graph_target("mean_squared_error", anchor)

        def refuse_eager_check(_value: jax.Array) -> jax.Array:
            raise AssertionError("cache packaging must not dispatch an eager finite check")

        with monkeypatch.context() as context:
            context.setattr(jnp, "isfinite", refuse_eager_check)
            retained = _cached_graph_arrays(produced.activation_cache)
        poisoned = retained._replace(output=retained.output.at[0, 0].set(jnp.nan))
        assert retained.forward_finite is None
        assert not bool(np.asarray(jax.jit(lambda graph: graph.finite)(poisoned)).item())

        # When: compiled jax.grad sees the poisoned cached output, then a clean retry succeeds.
        with monkeypatch.context() as context:
            context.setattr(autodiff_module, "_cached_graph_arrays", lambda _cache: poisoned)
            with pytest.raises(KernelError) as refusal:
                backward_with_jax_grad(configuration, parameters, produced, target)
        retry = backward_with_jax_grad(configuration, parameters, produced, target)

        # Then: the compiled status refused before consuming the cache or publishing its outputs.
        assert refusal.value.code is KernelErrorCode.NONFINITE
        assert (
            str(refusal.value)
            == "full-graph differentiation encountered a nonfinite defined intermediate"
        )
        borrowed = (
            *(entry.tensor_view for entry in parameters),
            *_retained_views(produced.activation_cache),
            target,
        )
        assert_complete_backward(retry, parameters, borrowed)

    @pytest.mark.parametrize(
        "batch_size", (pytest.param(1, id="one_row"), pytest.param(3, id="three_rows"))
    )
    def should_use_workload_shapes_and_one_use_cache_when_the_model_has_no_batch_fields(
        self, monkeypatch: pytest.MonkeyPatch, batch_size: int
    ) -> None:
        # Given: CPU-backed storage stands for ROCm while the real graph owners remain unchanged
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = replace(
            graph_configuration(),
            workload_configuration=WorkloadConfiguration(
                batch_size=batch_size, loss_identity="mean_squared_error"
            ),
        )
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)
        input_tensor = jax_backend.admit_host_array_on_device(
            np.full((batch_size, 3), 0.25, dtype=np.float32), anchor
        )
        target = jax_backend.admit_host_array_on_device(
            np.zeros((batch_size, 2), dtype=np.float32), anchor
        )

        # When: real forward/backward owners retain and consume this workload-bound cache
        produced = forward(configuration, parameters, input_tensor, batch_identity="current_batch")
        result = backward(configuration, parameters, produced, target)

        # Then: published shapes follow workload and successful publication consumes the cache once
        assert produced.output.descriptor.shape_dimensions == (batch_size, 2)
        assert result.input_gradient.descriptor.shape_dimensions == (batch_size, 3)
        assert np.isfinite(np.asarray(jax_backend.copy_to_host(result.loss))).all()
        assert len(result.gradient_registry) == len(parameters)
        with pytest.raises(
            KernelError, match=r"^backward requires one unconsumed matching graph activation cache$"
        ) as refusal:
            backward(configuration, parameters, produced, target)
        assert refusal.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE

    def should_keep_loss_specializations_distinct_when_model_and_batch_are_identical(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: one model/parameter set and distinct explicit loss workloads
        monkeypatch.setattr(jax_backend, "is_rocm_device", lambda _view: True)
        configuration = graph_configuration()
        anchor = jax_backend.admit_host_array(np.empty((1,), dtype=np.float32))
        parameters = initialize_graph_for_test(configuration, anchor)
        arrays = tuple(jax_backend.logical_array(entry.tensor_view) for entry in parameters)
        mse = WorkloadConfiguration(batch_size=2, loss_identity="mean_squared_error")
        softmax = WorkloadConfiguration(batch_size=2, loss_identity="softmax_cross_entropy")
        # When: the same model is specialized for both losses and evaluated on CPU
        input_array = jnp.ones((2, 3), dtype=jnp.float32)
        mse_function = _compiled_cached_jax_gradient(configuration.model_configuration, mse)
        softmax_function = _compiled_cached_jax_gradient(configuration.model_configuration, softmax)
        graph = complete_graph_forward(
            configuration.model_configuration,
            GraphNumericRoute(ElementDataType.FP32),
            arrays,
            input_array,
        )
        mse_result = mse_function(arrays, graph, jnp.zeros((2, 2), dtype=jnp.float32))
        softmax_result = softmax_function(arrays, graph, jnp.zeros((2,), dtype=jnp.uint32))
        assert mse_function is _compiled_cached_jax_gradient(configuration.model_configuration, mse)
        assert mse_function is not softmax_function

        # Then: cache keys cannot silently reuse the first loss and both gradient sets are complete
        for gradients, (loss, finite) in (mse_result, softmax_result):
            assert len(gradients[0]) == len(parameters)
            assert gradients[1].shape == (2, 3)
            assert np.isfinite(np.asarray(loss)).all()
            assert bool(np.asarray(finite))
