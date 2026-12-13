"""IREE artifact-resource limits, not another TensorPack implementation."""

from .resource_budget import GRAPH_RESOURCE_BUDGET, MAXIMUM_FILE_BYTE_COUNT

__all__ = ["GRAPH_RESOURCE_BUDGET", "MAXIMUM_FILE_BYTE_COUNT"]
