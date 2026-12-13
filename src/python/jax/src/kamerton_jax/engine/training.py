"""Atomic GRAPH-001 backward composition and publication."""

from __future__ import annotations

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import TensorView

from ._backward_result import BackwardResult
from .differentiation.autodiff_configuration import backward_with_jax_grad
from .forward import ForwardResult
from .parameters.parameter_registry import ParameterRegistry


def backward(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    forward_result: ForwardResult,
    target: TensorView,
) -> BackwardResult:
    """Compute and atomically publish one complete GRAPH-001 backward result via jax.grad."""

    return backward_with_jax_grad(configuration, parameters, forward_result, target)
