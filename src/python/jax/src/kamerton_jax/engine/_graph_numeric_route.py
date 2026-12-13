"""Engine-private NUMERICS-001 graph operand and storage boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from kamerton_jax import kernels
from kamerton_jax.data_type import ElementDataType, TensorView
from kamerton_jax.kernels._finiteness import _all_finite

# Specified: NUMERICS-001 BF16 format's exponent and stored fraction widths.
_BF16_EXPONENT_BITS = 8
_BF16_MANTISSA_BITS = 7


def _round_bfloat16(source: jax.Array) -> jax.Array:
    """Retain one semantic bf16 rounding point inside a fused compiled graph."""

    return jax.lax.reduce_precision(
        source,
        exponent_bits=_BF16_EXPONENT_BITS,
        mantissa_bits=_BF16_MANTISSA_BITS,
    ).astype(jnp.bfloat16)


@dataclass(frozen=True, slots=True)
class GraphNumericRoute:
    """Apply compute-mode operands, wide evaluation, and exact round-out boundaries."""

    compute_dtype: ElementDataType
    framework_gradient_derivation: bool = False
    prepared_parameters: bool = False

    def parameter_finite(self, source: jax.Array) -> jax.Array:
        """Prepared immutable stores were checked at owner preparation/adoption."""
        return jnp.asarray(True) if self.prepared_parameters else _all_finite(source)

    def matrix_activation_operand(self, source: jax.Array) -> jax.Array:
        """Keep a stored activation in its requested dtype for one matrix operation."""

        expected_dtype = jnp.bfloat16 if self.compute_dtype is ElementDataType.BF16 else jnp.float32
        if source.dtype != expected_dtype:
            raise ValueError("graph matrix activation differs from its compute store")
        return source

    def matrix_parameter_operand(self, source: jax.Array) -> jax.Array:
        """Round an fp32 master into the requested matrix operand dtype."""

        if self.prepared_parameters:
            return self.matrix_activation_operand(source)
        if source.dtype != jnp.float32:
            raise ValueError("graph matrix parameter is not an fp32 master")
        if self.compute_dtype is ElementDataType.BF16:
            return _round_bfloat16(source)
        return source

    def elementary_activation_operand(self, source: jax.Array) -> jax.Array:
        """Widen a stored activation only inside its compiled elementary operation."""

        return self.matrix_activation_operand(source).astype(jnp.float32)

    def elementary_parameter_operand(self, source: jax.Array) -> jax.Array:
        """Round a master to compute dtype and widen inside one compiled operation."""

        return self.matrix_parameter_operand(source).astype(jnp.float32)

    def store_activation_array(self, evaluated: jax.Array) -> jax.Array:
        """Round a compiled fp32 result into the declared activation-store dtype."""

        if evaluated.dtype != jnp.float32:
            raise ValueError("graph evaluation array is not fp32")
        if self.compute_dtype is ElementDataType.BF16:
            return _round_bfloat16(evaluated)
        return evaluated

    def initial_activation(self, source: TensorView) -> TensorView:
        """Publish a fresh compute-mode input store from the caller's fp32 input."""

        return kernels.dtype_conversion(source, self.compute_dtype).result
