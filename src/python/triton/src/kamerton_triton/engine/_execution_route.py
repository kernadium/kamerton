"""Shared compute-storage route authentication for Triton graph operations."""

from __future__ import annotations

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    NumericDataType,
)
from kamerton_triton.data_type import ElementDataType


class UnsupportedExecutionRouteError(ValueError):
    """The admitted execution tuple is outside the implemented graph route."""


def supports_execution_route(configuration: AdmittedConfiguration) -> bool:
    """Whether the route is matching FP32 or BF16 storage with FP32 masters and accumulation."""

    execution = configuration.execution_configuration
    return (
        execution.master_data_type is NumericDataType.FP32
        and execution.compute_data_type in (NumericDataType.FP32, NumericDataType.BF16)
        and execution.accumulation_data_type is NumericDataType.FP32
        and execution.storage_data_type is execution.compute_data_type
    )


def require_execution_route(configuration: AdmittedConfiguration) -> None:
    """Require matching FP32 or BF16 storage with FP32 masters and accumulation."""

    if not supports_execution_route(configuration):
        raise UnsupportedExecutionRouteError(
            "Triton graph requires matching fp32/bf16 compute storage and fp32 masters"
        )


def compute_element_dtype(configuration: AdmittedConfiguration) -> ElementDataType:
    """Resolve the already authenticated graph route to its storage descriptor dtype."""

    require_execution_route(configuration)
    return (
        ElementDataType.BF16
        if configuration.execution_configuration.compute_data_type is NumericDataType.BF16
        else ElementDataType.FP32
    )
