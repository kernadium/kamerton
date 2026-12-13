"""python_jax framework-derived operator gradients with only declared reverse stores.

Elementary operators use jax.vjp over their exact forward callable on compute-rounded
FP32 operands so parameter gradients stay FP32 and activation gradients have one declared
store. BF16 matrix projections keep BF16 operands with FP32 accumulation in both forward
and reverse products while preserving FP32 master parameter gradients. When a restored
forward output is supplied, the boundary returns those cached primal arrays directly while
reusing the identical pullback.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from kamerton_jax.data_type import ElementDataType
from kamerton_jax.kernels.matrix import _padded_bfloat16_matrix_product

from ._graph_numeric_route import GraphNumericRoute, _round_bfloat16


@dataclass(frozen=True, slots=True)
class _RestoredLeafSpec:
    """Static shape and dtype metadata for one restored primal array leaf."""

    shape: tuple[int, ...]
    dtype: np.dtype[Any]


def _zero_restored_cotangent(spec: _RestoredLeafSpec) -> jax.Array | np.ndarray:
    """Return a zero cotangent for floating leaves and float0 for non-differentiable leaves."""
    if jnp.issubdtype(spec.dtype, jnp.floating):
        return jnp.zeros(spec.shape, dtype=spec.dtype)
    return np.zeros(spec.shape, dtype=jax.dtypes.float0)


def _wide_cotangent(value: jax.Array) -> jax.Array:
    """Widen BF16 output adjoints; preserve FP32 and nondifferentiable float0 leaves."""
    if value.dtype != jnp.bfloat16:
        return value
    # A fan-in's BF16 add is itself a declared reverse store. XLA can otherwise
    # forward its wide accumulator through the immediately following conversion.
    # Preserve that existing store before widening, just as the primal route does.
    return _round_bfloat16(value.astype(jnp.float32)).astype(jnp.float32)


def _stored_bfloat16_cotangent(value: jax.Array) -> jax.Array:
    """Preserve a declared BF16 reverse store before feeding BF16 matrix pullbacks."""
    return _round_bfloat16(value.astype(jnp.float32))


def _apply_restored_boundary[Result](
    own_forward: Callable[..., Result],
    residuals_of: Callable[[tuple[jax.Array, ...]], tuple[jax.Array, ...]],
    pullback: Callable[[tuple[jax.Array, ...], Result], tuple[jax.Array, ...]],
    operands: tuple[jax.Array, ...],
    restored_output: Result | None,
) -> Result:
    if restored_output is None:
        boundary = jax.custom_vjp(own_forward)

        def forward_rule(*inputs: jax.Array) -> tuple[Result, tuple[jax.Array, ...]]:
            return own_forward(*inputs), residuals_of(inputs)

        boundary.defvjp(forward_rule, pullback)
        return boundary(*operands)

    restored_specs = jax.tree_util.tree_map(
        lambda leaf: _RestoredLeafSpec(leaf.shape, leaf.dtype), restored_output
    )

    def restored_forward(_restored: Result, *inputs: jax.Array) -> Result:
        return own_forward(*inputs)

    restored_boundary = jax.custom_vjp(restored_forward)

    def restored_forward_rule(
        restored: Result, *inputs: jax.Array
    ) -> tuple[Result, tuple[jax.Array, ...]]:
        return restored, residuals_of(inputs)

    def restored_backward_rule(
        residuals: tuple[jax.Array, ...], cotangent: Result
    ) -> tuple[object, ...]:
        zero_restored = jax.tree_util.tree_map(
            _zero_restored_cotangent,
            restored_specs,
            is_leaf=lambda node: isinstance(node, _RestoredLeafSpec),
        )
        return (zero_restored, *pullback(residuals, cotangent))

    restored_boundary.defvjp(restored_forward_rule, restored_backward_rule)
    return restored_boundary(restored_output, *operands)


def framework_operator[Result](
    route: GraphNumericRoute,
    forward: Callable[..., Result],
    operands: tuple[jax.Array, ...],
    *,
    parameter_indices: tuple[int, ...] = (),
    restored_output: Result | None = None,
) -> Result:
    """Derive an existing operator, evaluating its exact callable in accumulation dtype.

    Actual forward operands select the unchanged compute/store route. VJP inputs
    are the same compute operands widened to the declared accumulation dtype;
    parameter roles return FP32 while activation roles have exactly one store.
    When ``restored_output`` is supplied, the primal pass returns those retained
    arrays without re-evaluating ``forward`` while reusing the identical pullback.
    """

    def own_forward(*inputs: jax.Array) -> Result:
        evaluated_dtype = (
            ElementDataType.BF16 if inputs[0].dtype == jnp.bfloat16 else ElementDataType.FP32
        )
        return forward(GraphNumericRoute(evaluated_dtype), *inputs)

    def wide_operands(inputs: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        return tuple(
            route.elementary_parameter_operand(value)
            if index in parameter_indices
            else value.astype(jnp.float32)
            for index, value in enumerate(inputs)
        )

    def wide_pullback(
        wide_inputs: tuple[jax.Array, ...], cotangent: Result
    ) -> tuple[jax.Array, ...]:
        _value, pullback = jax.vjp(own_forward, *wide_inputs)
        gradients = pullback(jax.tree_util.tree_map(_wide_cotangent, cotangent))
        return tuple(
            value.astype(jnp.float32)
            if index in parameter_indices
            else route.store_activation_array(value)
            for index, value in enumerate(gradients)
        )

    return _apply_restored_boundary(
        own_forward, wide_operands, wide_pullback, operands, restored_output
    )


def projection_operator(
    route: GraphNumericRoute,
    forward: Callable[..., tuple[jax.Array, jax.Array]],
    operands: tuple[jax.Array, ...],
    *,
    has_bias: bool = False,
    restored_output: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Dispatch a linear/affine projection to the BF16 matrix or FP32 framework boundary."""
    if route.compute_dtype is not ElementDataType.BF16:
        return framework_operator(
            route,
            forward,
            operands,
            parameter_indices=(1, 2) if has_bias else (1,),
            restored_output=restored_output,
        )

    def own_forward(*inputs: jax.Array) -> tuple[jax.Array, jax.Array]:
        return forward(GraphNumericRoute(ElementDataType.BF16), *inputs)

    def matrix_operands(inputs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        return (
            route.matrix_activation_operand(inputs[0]),
            route.matrix_parameter_operand(inputs[1]),
        )

    def matrix_pullback(
        saved: tuple[jax.Array, ...], cotangent: tuple[jax.Array, jax.Array]
    ) -> tuple[jax.Array, ...]:
        compute_input, compute_weight = saved
        upstream = _stored_bfloat16_cotangent(cotangent[0])
        input_wide, _input_finite = _padded_bfloat16_matrix_product(upstream, compute_weight, 1, 0)
        weight_gradient, _weight_finite = _padded_bfloat16_matrix_product(
            upstream, compute_input, 0, 0
        )
        input_gradient = route.store_activation_array(input_wide)
        if has_bias:
            bias_gradient = jnp.sum(upstream.astype(jnp.float32), axis=0, dtype=jnp.float32)
            return (input_gradient, weight_gradient, bias_gradient)
        return (input_gradient, weight_gradient)

    return _apply_restored_boundary(
        own_forward, matrix_operands, matrix_pullback, operands, restored_output
    )
