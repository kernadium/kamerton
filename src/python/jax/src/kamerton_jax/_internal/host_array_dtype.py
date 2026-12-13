"""Exact host-dtype admission checks before and after JAX device placement."""

from __future__ import annotations

from typing import cast

import jax
import jax.numpy as jnp

from kamerton_jax.data_type.layout import TensorViewError, TensorViewErrorCode

_EXACT_X64_DTYPES = frozenset((jnp.dtype("float64"), jnp.dtype("uint64")))


def _explicit_dtype(values: object) -> jnp.dtype | None:
    requested = getattr(values, "dtype", None)
    if requested is None:
        return None
    try:
        return cast(jnp.dtype, jnp.dtype(requested))
    except TypeError:
        return None


def require_available(values: object) -> None:
    """Refuse explicit 64-bit owners before default JAX silently narrows them."""

    requested = _explicit_dtype(values)
    if requested in _EXACT_X64_DTYPES and not jax.config.x64_enabled:
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "exact fp64/uint64 host admission requires JAX_ENABLE_X64=1 at process start",
        )


def require_preserved(values: object, array: jax.Array) -> None:
    """Authenticate that placement retained an explicitly declared host dtype."""

    requested = _explicit_dtype(values)
    if requested is not None and requested != jnp.dtype(array.dtype):
        raise TensorViewError(
            TensorViewErrorCode.UNSUPPORTED_ELEMENT_DTYPE,
            "JAX device placement changed the caller's explicit host dtype",
        )
