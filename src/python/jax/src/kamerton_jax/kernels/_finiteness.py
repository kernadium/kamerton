"""Two-stage device finiteness reductions that preserve inner-axis parallelism."""

from __future__ import annotations

import jax
import jax.numpy as jnp

_MULTI_AXIS_RANK = 2
_MAX_INT32_FLAG_SUM = (1 << 31) - 1


def _all_along_last_axis(mask: jax.Array) -> jax.Array:
    """Reduce the innermost axis of a boolean mask via a bounded int32 non-finite count."""
    axis_size = int(mask.shape[-1])
    if axis_size > _MAX_INT32_FLAG_SUM:
        raise ValueError(
            "int32 finiteness reduction requires fewer than 2^31 flags per accumulator, "
            f"got {axis_size}"
        )
    return jnp.sum(jnp.logical_not(mask).astype(jnp.int32), axis=-1, dtype=jnp.int32) == 0


def _reduce_all(mask: jax.Array) -> jax.Array:
    """Reduce a boolean mask to a scalar, collapsing inner axes before outer."""
    reduced = jnp.asarray(mask, dtype=jnp.bool_)
    while reduced.ndim >= _MULTI_AXIS_RANK:
        reduced = _all_along_last_axis(reduced)
    if reduced.ndim == 0:
        return reduced
    return _all_along_last_axis(reduced)


def _row_finite(*values: jax.Array) -> jax.Array:
    """Return a rank-1 (or scalar) finiteness mask across same-shape arrays."""
    mask = jnp.isfinite(values[0])
    for value in values[1:]:
        mask = mask & jnp.isfinite(value)
    while mask.ndim >= _MULTI_AXIS_RANK:
        mask = _all_along_last_axis(mask)
    return mask


def _all_finite(*values: jax.Array) -> jax.Array:
    """Return scalar True iff every element across same-shape arrays is finite."""
    return _reduce_all(_row_finite(*values))


__all__ = ["_all_finite", "_reduce_all", "_row_finite"]
