"""Exact precision-route authentication, independent of repeatability assessment."""

from __future__ import annotations

from kamerton_jax.configuration import ConfigurationRecord
from kamerton_jax.data_type import ElementDataType


class UnsupportedExecutionRouteError(ValueError):
    """The configuration requests an unimplemented graph execution tuple."""


def require_graph_execution_route(
    configuration: ConfigurationRecord,
) -> ElementDataType:
    """Resolve unchanged graph arithmetic and explicit precision boundaries."""

    execution = configuration.execution_configuration
    if (
        execution.master_dtype != "fp32"
        or execution.accumulation_dtype != "fp32"
        or execution.compute_dtype != execution.storage_dtype
        or execution.compute_dtype not in ("bf16", "fp32")
    ):
        raise UnsupportedExecutionRouteError(
            "JAX graph execution requires "
            "fp32 master/accumulation, and matching "
            "bf16 or fp32 compute/storage"
        )
    return ElementDataType.BF16 if execution.compute_dtype == "bf16" else ElementDataType.FP32
