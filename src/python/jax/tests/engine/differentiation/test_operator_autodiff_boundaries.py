"""Actual framework callable/store controls; not synthetic numerical acceptance."""

from collections.abc import Callable
from dataclasses import replace
from typing import Literal, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from runner.inspection.private_capture_test_support import private_capture_fixture

from engine.graph_test_support import LossIdentity, graph_configuration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._composed_graph_execution import _cached_graph_arrays
from kamerton_jax.engine._configuration import GraphSpecification
from kamerton_jax.engine._differentiable_graph import _projection, complete_graph_loss
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine._operator_autodiff import _wide_cotangent
from kamerton_jax.engine.differentiation._differentiation_boundary import (
    array_inputs,
    prepare_differentiation,
)
from kamerton_jax.engine.differentiation.autodiff_configuration import (
    _compiled_cached_jax_gradient,
    require_jax_grad_configuration,
)


class WhenExistingOperatorsUseTheirOwnFrameworkPullbacks:
    def should_retain_fanin_store_when_compiled_bfloat16_cotangent_is_widened(self) -> None:
        # Given: a halfway sum whose odd BF16 mantissa must round to the even neighbor.
        left = jnp.asarray([1.0078125], dtype=jnp.bfloat16)
        right = jnp.asarray([0.00390625], dtype=jnp.bfloat16)
        # When: the existing reverse boundary widens the compiled fan-in's stored cotangent.
        widened = jax.jit(
            lambda left_value, right_value: _wide_cotangent(left_value + right_value)
        )(left, right)
        # Then: the declared store survives fusion, rather than forwarding the wide sum.
        assert widened.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(widened), np.asarray([1.015625], dtype=np.float32))

    def should_use_same_forward_callable_when_each_boundary_derives_its_wide_reverse(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: actual BF16 graph arrays and the real framework construction APIs.
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch,
            "softmax_cross_entropy",
            "bf16",
            configuration_id="jax_grad",
            output_bias=True,
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        primals: list[Callable[..., object]] = []
        derived: list[Callable[..., object]] = []
        custom_vjp, vjp = jax.custom_vjp, jax.vjp

        def _underlying_forward(function: Callable[..., object]) -> Callable[..., object]:
            if function.__name__ == "restored_forward" and function.__closure__:
                for cell in function.__closure__:
                    value = cell.cell_contents
                    if callable(value) and getattr(value, "__name__", "") == "own_forward":
                        return cast(Callable[..., object], value)
            return function

        def observed_boundary(function: Callable[..., object]) -> object:
            primals.append(_underlying_forward(function))
            return custom_vjp(function)

        def observed_vjp(function: Callable[..., object], *inputs: jax.Array) -> object:
            assert any(function is primal for primal in primals)
            assert all(value.dtype == jnp.float32 for value in inputs)
            derived.append(function)
            return vjp(function, *inputs)

        monkeypatch.setattr(jax, "custom_vjp", observed_boundary)
        monkeypatch.setattr(jax, "vjp", observed_vjp)
        parameter_arrays, _input_array, target_array = array_inputs(request)
        graph = _cached_graph_arrays(request.activation_cache)
        _compiled_cached_jax_gradient.cache_clear()
        # When: the real graph's selected driver derives every existing operator boundary.
        compiled = _compiled_cached_jax_gradient(
            request.model, request.workload, ElementDataType.BF16
        )
        result = compiled(parameter_arrays, graph, target_array)
        result[1][0].block_until_ready()
        lowered_ir = str(
            compiled.lower(parameter_arrays, graph, target_array).compiler_ir(dialect="stablehlo")
        )
        backward_dots = tuple(
            line.strip() for line in lowered_ir.splitlines() if "stablehlo.dot_general" in line
        )
        # Then: elementary VJP subjects are their own primal callables and every BF16 backward dot
        # keeps BF16 operands with FP32 accumulation.
        assert derived
        assert len(derived) < len(primals)
        assert all(any(subject is primal for primal in primals) for subject in derived)
        assert backward_dots
        for dot_line in backward_dots:
            signature = dot_line.rsplit(" : ", maxsplit=1)[1]
            operand_text, result_type = signature.split(" -> ", maxsplit=1)
            operand_types = operand_text.removeprefix("(").removesuffix(")").split(", ")
            assert all(operand_type.endswith("xbf16>") for operand_type in operand_types)
            assert "lhs_precision_type = bf16" in dot_line
            assert "allow_imprecise_accumulation = false" in dot_line
            assert result_type.endswith("xf32>")
        assert all(value.dtype == jnp.float32 for value in result[0][0])
        assert result[0][1].dtype == jnp.bfloat16

    def should_preserve_parameter_low_bits_when_bfloat16_projection_derives_wide_gradients(
        self,
    ) -> None:
        # Given: stored BF16 operands whose exact single-product gradient has FP32 low bits.
        inputs = jnp.asarray([[1.0078125]], dtype=jnp.bfloat16)
        weight = jnp.asarray([[1.0078125]], dtype=jnp.float32)
        upstream = jnp.asarray([[1.0078125]], dtype=jnp.bfloat16)
        route = GraphNumericRoute(ElementDataType.BF16, framework_gradient_derivation=True)
        # When: JAX derives the projection's own wide callable through the declared boundary.
        _output, pullback = jax.vjp(
            lambda inputs, weight: _projection(route, inputs, weight)[0], inputs, weight
        )
        input_gradient, parameter_gradient = pullback(upstream)
        # Then: activation adjoints store BF16, but the parameter store is truly wide FP32.
        assert input_gradient.dtype == jnp.bfloat16
        assert parameter_gradient.dtype == jnp.float32
        words = np.asarray(parameter_gradient).view(np.uint32)
        assert bool(np.any(words & np.uint32(0xFFFF)))

    @pytest.mark.parametrize(
        "compute", (pytest.param("fp32", id="fp32"), pytest.param("bf16", id="bf16"))
    )
    @pytest.mark.parametrize(
        "loss",
        (
            pytest.param("mean_squared_error", id="mse"),
            pytest.param("softmax_cross_entropy", id="softmax"),
        ),
    )
    @pytest.mark.parametrize(
        "output_bias", (pytest.param(False, id="no_bias"), pytest.param(True, id="bias"))
    )
    def should_match_direct_jax_grad_bits_without_recomputing_forward_when_cache_is_restored(
        self,
        monkeypatch: pytest.MonkeyPatch,
        compute: Literal["fp32", "bf16"],
        loss: LossIdentity,
        output_bias: bool,
    ) -> None:
        # Given: real graph inputs and their retained forward cache on CPU.
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch, loss, compute, configuration_id="jax_grad", output_bias=output_bias
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        parameter_arrays, input_array, target_array = array_inputs(request)
        graph = _cached_graph_arrays(request.activation_cache)
        dtype = request.activation_cache.input_tensor.descriptor.element_dtype
        route = GraphNumericRoute(dtype, framework_gradient_derivation=True)

        def direct_loss(
            param_values: tuple[jax.Array, ...],
            inp: jax.Array,
            tgt: jax.Array,
        ) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
            loss_result = complete_graph_loss(
                GraphSpecification(request.model, request.workload), route, param_values, inp, tgt
            )
            return loss_result.loss, (loss_result.loss, loss_result.finite)

        direct_fn = jax.jit(jax.grad(direct_loss, argnums=(0, 1), has_aux=True))
        cached_fn = _compiled_cached_jax_gradient(request.model, request.workload, dtype)
        # When: direct jax.grad and restored-cache jax.grad execute and lower to StableHLO.
        (direct_params, direct_input), (direct_loss_val, direct_finite) = direct_fn(
            parameter_arrays, input_array, target_array
        )
        (cached_params, cached_input), (cached_loss, cached_finite) = cached_fn(
            parameter_arrays, graph, target_array
        )
        direct_ir = str(
            direct_fn.lower(parameter_arrays, input_array, target_array).compiler_ir(
                dialect="stablehlo"
            )
        )
        cached_ir = str(
            cached_fn.lower(parameter_arrays, graph, target_array).compiler_ir(dialect="stablehlo")
        )
        # Then: every output bit is identical and restored-cache drops all forward dot_generals.
        assert bool(np.asarray(direct_finite)) and bool(np.asarray(cached_finite))
        assert np.asarray(cached_loss).tobytes() == np.asarray(direct_loss_val).tobytes()
        assert np.asarray(cached_input).tobytes() == np.asarray(direct_input).tobytes()
        assert tuple(np.asarray(grad).tobytes() for grad in cached_params) == tuple(
            np.asarray(grad).tobytes() for grad in direct_params
        )
        forward_projection_count = 2 + 3 * request.model.block_count
        assert direct_ir.count("stablehlo.dot_general") == 3 * forward_projection_count
        assert cached_ir.count("stablehlo.dot_general") == 2 * forward_projection_count

    def should_refuse_unsupported_configuration_id_when_gradient_configuration_is_validated(
        self,
    ) -> None:
        # Given: a configuration naming an unsupported configuration_id.
        base = graph_configuration()
        unsupported = replace(
            base,
            execution_configuration=replace(
                base.execution_configuration, configuration_id="unsupported_route_id"
            ),
        )
        # When: the single-route validator inspects configuration_id.
        with pytest.raises(
            ValueError, match=r"^JAX configuration_id must select jax_grad$"
        ) as refusal:
            require_jax_grad_configuration(unsupported)
        # Then: the unsupported configuration_id is refused fail-closed without fallback.
        assert type(refusal.value) is ValueError


class WhenBfloat16GraphStatisticsAreStored:
    def should_keep_native_statistics_wide_when_forward_uses_bfloat16_activations(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the actual BF16 graph with a nonuniform softmax and RMS statistics.
        configuration, parameters, forward, _unused, target = private_capture_fixture(
            monkeypatch, "softmax_cross_entropy", "bf16", configuration_id="jax_grad"
        )
        request = prepare_differentiation(configuration, parameters, forward, target)
        # When: the existing owned graph/loss produces its actual native statistic arrays.
        result = jax.jit(
            lambda parameters, inputs, targets: complete_graph_loss(
                GraphSpecification(request.model, request.workload),
                GraphNumericRoute(ElementDataType.BF16, framework_gradient_derivation=True),
                parameters,
                inputs,
                targets,
            )
        )(*array_inputs(request))
        probability = cast(jax.Array, result.softmax_probability)
        statistics = (
            probability,
            *(block.mean_square for block in result.graph.blocks),
            *(block.inverse_root_mean_square for block in result.graph.blocks),
            result.graph.final_mean_square,
            result.graph.final_inverse_root_mean_square,
        )
        # Then: storage is FP32 itself, with a discriminator that a widened BF16 store loses.
        assert result.graph.output.dtype == jnp.bfloat16
        assert all(value.dtype == jnp.float32 for value in statistics)
        assert all(
            bool(np.any(np.asarray(value).view(np.uint32) & np.uint32(0xFFFF)))
            for value in statistics
        )
