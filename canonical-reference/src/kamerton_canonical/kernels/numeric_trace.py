"""Immutable canonical observations used to derive TOL-001 graph assets."""

from dataclasses import dataclass
from typing import Literal, final

import numpy as np
from numpy.typing import NDArray

from ..data_type import (
    Float64Tensor,
    FloatTensor,
    NumericMode,
    immutable_float64_tensor,
    immutable_float_tensor,
)

type ElementaryFunctionFamily = Literal["division", "exp", "log", "reciprocal", "sqrt"]


@final
@dataclass(frozen=True, slots=True)
class StoreTrace:
    """Retain one declared store's canonical pre-round value and immutable stored value."""

    site: str
    numeric_mode: NumericMode
    pre_round: Float64Tensor
    stored: FloatTensor


@final
@dataclass(frozen=True, slots=True)
class ReductionTrace:
    """Retain canonical-only inputs required by the TOL-001 accumulation kernel."""

    site: str
    operation_family: str
    signed_result: Float64Tensor
    absolute_term_sum: Float64Tensor
    reduction_extent: int


@final
@dataclass(frozen=True, slots=True)
class ElementaryFunctionTrace:
    """Retain one sanctioned elementary route's exact canonical arguments and result."""

    site: str
    function_family: ElementaryFunctionFamily
    arguments: tuple[Float64Tensor, ...]
    result: Float64Tensor
    logical_shape: tuple[int, ...]
    logical_flat_indices: NDArray[np.uint64] | None


@final
@dataclass(frozen=True, slots=True)
class AnalyticDependencyTrace:
    """Retain one canonical graph edge and its nonnegative analytic amplification."""

    source_comparison_id: str
    target_comparison_id: str
    amplification_factor: float
    physical_reason_id: str


@final
@dataclass(frozen=True, slots=True)
class NumericTrace:
    """Carry immutable raw graph observations without an engine-specific verdict."""

    stores: tuple[StoreTrace, ...]
    reductions: tuple[ReductionTrace, ...]
    elementary_functions: tuple[ElementaryFunctionTrace, ...]
    analytic_dependencies: tuple[AnalyticDependencyTrace, ...]


class NumericTraceRecorder:
    """Collect raw observations during one forward or backward evaluation when requested."""

    def __init__(self) -> None:
        self._stores: list[StoreTrace] = []
        self._reductions: list[ReductionTrace] = []
        self._elementary_functions: list[ElementaryFunctionTrace] = []
        self._analytic_dependencies: list[AnalyticDependencyTrace] = []

    def record_store(
        self,
        site: str,
        numeric_mode: NumericMode,
        pre_round: Float64Tensor,
        stored: FloatTensor,
    ) -> None:
        self._stores.append(
            StoreTrace(
                site,
                numeric_mode,
                immutable_float64_tensor(pre_round),
                immutable_float_tensor(stored),
            )
        )

    def record_reduction(
        self,
        site: str,
        operation_family: str,
        signed_result: Float64Tensor,
        absolute_term_sum: Float64Tensor,
        reduction_extent: int,
    ) -> None:
        self._reductions.append(
            ReductionTrace(
                site,
                operation_family,
                immutable_float64_tensor(signed_result),
                immutable_float64_tensor(absolute_term_sum),
                reduction_extent,
            )
        )

    def record_elementary_function(self, trace: ElementaryFunctionTrace) -> None:
        """Snapshot one elementary observation, including optional branch index mapping."""

        if type(trace) is not ElementaryFunctionTrace:
            raise TypeError("trace must be an exact ElementaryFunctionTrace")
        immutable_indices = None
        if trace.logical_flat_indices is not None:
            source_indices = np.asarray(trace.logical_flat_indices, dtype=np.uint64)
            immutable_indices = np.frombuffer(
                source_indices.tobytes(order="C"), dtype=np.uint64
            ).reshape(source_indices.shape)
        self._elementary_functions.append(
            ElementaryFunctionTrace(
                trace.site,
                trace.function_family,
                tuple(immutable_float64_tensor(argument) for argument in trace.arguments),
                immutable_float64_tensor(trace.result),
                trace.logical_shape,
                immutable_indices,
            )
        )

    def record_analytic_dependency(
        self,
        source_comparison_id: str,
        target_comparison_id: str,
        amplification_factor: float,
        physical_reason_id: str,
    ) -> None:
        self._analytic_dependencies.append(
            AnalyticDependencyTrace(
                source_comparison_id,
                target_comparison_id,
                amplification_factor,
                physical_reason_id,
            )
        )

    def freeze(self) -> NumericTrace:
        """Return one immutable snapshot without deriving any comparison threshold."""

        return NumericTrace(
            tuple(self._stores),
            tuple(self._reductions),
            tuple(self._elementary_functions),
            tuple(self._analytic_dependencies),
        )
