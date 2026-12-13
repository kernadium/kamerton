"""Inactive selected same-run reverse values; no codec, route claim or graph replay."""

from typing import NamedTuple

import jax

CAPTURE_SIGNAL_GROUPS = (
    "gated_activation_gradients",
    "layer_activation_gradients",
    "output_gradient",
    "per_sample_losses",
)


class DiagnosticReverseArrays(NamedTuple):
    """Only explicitly selected arrays, in configured ordinal order."""

    gated_activation_gradients: tuple[jax.Array, ...] | None
    layer_activation_gradients: tuple[jax.Array, ...] | None
    output_gradient: jax.Array | None


class DiagnosticCaptureArrays(NamedTuple):
    """Selected same-run reverse signals and optional FP32 loss rows."""

    reverse: DiagnosticReverseArrays
    per_sample_losses: jax.Array | None


def require_capture_signal_groups(groups: tuple[str, ...]) -> tuple[str, ...]:
    """Admit exact sorted nonempty signal names before an inactive capture execution."""
    if (
        type(groups) is not tuple
        or not groups
        or any(type(group) is not str or group not in CAPTURE_SIGNAL_GROUPS for group in groups)
        or tuple(sorted(set(groups), key=lambda item: item.encode("utf-8"))) != groups
    ):
        raise ValueError("diagnostic capture requires complete sorted unique known signal groups")
    return groups
