"""Shared sign-selected sigmoid evaluation for SiLU operations."""

from std.math import exp


def _stable_sigmoid(value: Float32) -> Float32:
    """Round the wide standard exponential before ordered fp32 arithmetic."""

    var wide_value = Float64(value)
    var exponential = Float32(
        exp(-wide_value) if value >= 0 else exp(wide_value)
    )
    if value >= 0:
        return 1 / (1 + exponential)
    return exponential / (1 + exponential)
