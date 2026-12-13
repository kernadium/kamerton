"""Authenticated immutable publication for one complete python_jax graph backward."""

from __future__ import annotations

from typing import ClassVar, final

from kamerton_python_shared.graph.records import BackwardResultFields

from kamerton_jax.data_type import ElementDataType, TensorView

from ._owned_tensor import (
    OutputAuthentication,
    OwnedTensorAuthenticationError,
    storage_identities,
    validate_fresh_fp32_output,
    validate_fresh_output,
)
from .parameters.gradient_registry import GradientRegistry, _GradientPublicationScope


@final
class BackwardResult(BackwardResultFields[TensorView, GradientRegistry]):
    """One complete loss, input gradient, and canonical parameter-gradient registry."""

    __slots__ = ("_gradient_registry", "_input_gradient", "_loss")
    _immutability_message: ClassVar[str] = "BackwardResult is immutable"

    def __init__(self) -> None:
        raise TypeError("BackwardResult values are created only by engine.backward")

    @classmethod
    def _create(
        cls,
        loss: TensorView,
        input_gradient: TensorView,
        gradient_registry: GradientRegistry,
        input_gradient_specification: tuple[tuple[int, ...], ElementDataType],
        scope: _GradientPublicationScope,
    ) -> BackwardResult:
        if type(gradient_registry) is not GradientRegistry:
            raise OwnedTensorAuthenticationError("backward result requires an exact registry")
        gradient_views = tuple(entry.tensor_view for entry in gradient_registry)
        authentication = OutputAuthentication(
            scope.borrowed_views[0],
            storage_identities((*scope.borrowed_views, *gradient_views)),
            scope.batch_finite_status,
        )
        validate_fresh_fp32_output(loss, (), authentication, "graph loss")
        validate_fresh_output(
            input_gradient,
            input_gradient_specification,
            authentication,
            "graph input gradient",
        )
        result = object.__new__(cls)
        object.__setattr__(result, "_loss", loss)
        object.__setattr__(result, "_input_gradient", input_gradient)
        object.__setattr__(result, "_gradient_registry", gradient_registry)
        return result
