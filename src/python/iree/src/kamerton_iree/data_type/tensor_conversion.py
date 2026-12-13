"""Backend-free direct conversion of authenticated binary64 tensor views."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum

from .finite_validation import BFloat16Bits, Binary32Bits, DataTypeError
from .scalar_conversion import convert_scalar
from .tensor_view import TensorView, _authenticated_tensor_view


class TensorConversionRoute(StrEnum):
    """The two frozen direct-RNE tensor conversion routes."""

    BINARY64_TO_BINARY32_DIRECT_RNE_V1 = "fp64_to_fp32_direct_rne_v1"
    BINARY64_TO_BFLOAT16_DIRECT_RNE_V1 = "fp64_to_bf16_direct_rne_v1"


@dataclass(frozen=True, slots=True)
class TensorConversionResult:
    """Fresh canonical bit storage and the exact conversion route executed."""

    destination: TensorView
    executed_route: TensorConversionRoute
    materialization_count: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if type(self.destination) is not TensorView:
            raise DataTypeError("tensor conversion destination must be an exact TensorView")
        if type(self.executed_route) is not TensorConversionRoute:
            raise DataTypeError("tensor conversion route is outside the closed registry")


def _logical_source_bits(source: TensorView) -> Iterator[int]:
    dimensions = source.descriptor.shape_dimensions
    if not dimensions:
        yield source.value_at(())
        return
    logical_indices = [0] * len(dimensions)
    for _ in range(source.descriptor.checked_element_count):
        yield source.value_at(tuple(logical_indices))
        for axis in range(len(dimensions) - 1, -1, -1):
            logical_indices[axis] += 1
            if logical_indices[axis] < dimensions[axis]:
                break
            logical_indices[axis] = 0


def convert_tensor(
    source: TensorView,
    route: Binary32Bits | BFloat16Bits,
) -> TensorConversionResult:
    """Convert one authenticated binary64 view to fresh canonical bit storage."""
    snapshot = _authenticated_tensor_view(source)
    if snapshot.descriptor.element_dtype != "fp64":
        raise DataTypeError("tensor conversion source dtype must be fp64")
    if type(route) is Binary32Bits:
        destination_dtype = "fp32"
        executed_route = TensorConversionRoute.BINARY64_TO_BINARY32_DIRECT_RNE_V1
    elif type(route) is BFloat16Bits:
        destination_dtype = "bf16"
        executed_route = TensorConversionRoute.BINARY64_TO_BFLOAT16_DIRECT_RNE_V1
    else:
        raise DataTypeError("tensor conversion requires a binary32 or bfloat16 route tag")

    destination_bits = tuple(
        convert_scalar(value, route) for value in _logical_source_bits(snapshot)
    )
    destination = TensorView.canonical(
        destination_bits,
        snapshot.descriptor.shape_dimensions,
        destination_dtype,
    )
    return TensorConversionResult(destination, executed_route)
