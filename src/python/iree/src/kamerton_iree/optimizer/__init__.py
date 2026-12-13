"""Typed optimizer error definitions for the JAX-exported StableHLO/IREE projection."""

from .errors import OptimizerStateError, OptimizerStateErrorCode

__all__ = [
    "OptimizerStateError",
    "OptimizerStateErrorCode",
]
