"""CPU firing controls for actual compound formulas, not ROCm qualification."""

import jax
import jax.numpy as jnp
import numpy as np

from engine.graph_test_support import graph_configuration
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine._differentiable_graph import _gated_activation, _output_prediction
from kamerton_jax.engine._graph_numeric_route import GraphNumericRoute
from kamerton_jax.engine._graph_parameters import OutputHeadParameterArrays


def test_should_keep_gate_internal_when_compound_swiglu_is_evaluated() -> None:
    # Given: a raw zero gate, whose SiLU is zero but whose derivative is exactly one half.
    route = GraphNumericRoute(ElementDataType.FP32, framework_gradient_derivation=True)
    up_projection = jnp.array([[2.0]], dtype=jnp.float32)
    gate_projection = jnp.array([[0.0]], dtype=jnp.float32)
    result_gradient = jnp.array([[3.0]], dtype=jnp.float32)

    def evaluate(
        up: jax.Array, gate: jax.Array, upstream: jax.Array
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        gated, pullback, finite = jax.vjp(
            lambda left, right: _gated_activation(route, left, right), up, gate, has_aux=True
        )
        up_grad, gate_grad = pullback(upstream)
        return gated, up_grad, gate_grad, finite

    # When: the actual forward and framework-derived compound pullback execute on CPU.
    gated_activation, up_projection_gradient, gate_projection_gradient, finite = jax.jit(evaluate)(
        up_projection, gate_projection, result_gradient
    )
    # Then: exact closed forms include SiLU's derivative without a stored intermediate.
    assert bool(finite)
    np.testing.assert_array_equal(np.asarray(gated_activation), [[0.0]])
    np.testing.assert_array_equal(np.asarray(up_projection_gradient), [[0.0]])
    np.testing.assert_array_equal(np.asarray(gate_projection_gradient), [[3.0]])


def test_should_add_bias_before_only_output_round_when_bfloat16_head_is_evaluated() -> None:
    # Given: wide sum 2.015625 rounds to 0x4001, while a pre-bias round produces 0x4000.
    model = graph_configuration(compute_dtype="bf16", output_bias=True).model_configuration
    route = GraphNumericRoute(ElementDataType.BF16)
    inputs = jnp.array([[1.0, 1.0078125]], dtype=jnp.bfloat16)
    weights = jnp.array([[1.0, 1.0]], dtype=jnp.float32)
    bias = jnp.array([0.0078125], dtype=jnp.float32)
    # When: the actual output-head formula executes, not a separately copied affine helper.
    result, finite = _output_prediction(
        model, route, OutputHeadParameterArrays(weights, bias), inputs
    )
    # Then: the only BF16 round is after the wide matrix sum and bias addition.
    assert int(np.asarray(result).view(np.uint16).item()) == 0x4001
    assert bool(finite)
