"""Typed residual-kernel refusals and execution failures."""

from enum import StrEnum


class KernelErrorCode(StrEnum):
    """Stable result codes for the first Triton graph-operator tranche."""

    RANK_MISMATCH = "rank_mismatch"
    EMPTY_SHAPE = "empty_shape"
    SHAPE_MISMATCH = "shape_mismatch"
    DIMENSION_MISMATCH = "dimension_mismatch"
    SHARED_DIMENSION_MISMATCH = "shared_dimension_mismatch"
    CLASS_INDEX_OUT_OF_RANGE = "class_index_out_of_range"
    INVALID_EPSILON = "invalid_epsilon"
    STALE_OR_MISSING_CACHE = "stale_or_missing_cache"
    EXTENT_OVERFLOW = "extent_overflow"
    ELEMENT_COUNT_OVERFLOW = "element_count_overflow"
    DTYPE_MISMATCH = "dtype_mismatch"
    UNSUPPORTED_ELEMENT_DTYPE = "unsupported_element_dtype"
    UNSUPPORTED_SOURCE_DTYPE = "unsupported_source_dtype"
    UNSUPPORTED_DESTINATION_DTYPE = "unsupported_destination_dtype"
    UNSUPPORTED_VIEW = "unsupported_view"
    UNSUPPORTED_VIEW_OR_DTYPE = "unsupported_view_or_dtype"
    DEVICE_MISMATCH = "device_mismatch"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    TRITON_RUNTIME_UNAVAILABLE = "triton_runtime_unavailable"
    AUTOGRAD_TENSOR_UNSUPPORTED = "autograd_tensor_unsupported"
    OUTPUT_ALLOCATION_FAILED = "output_allocation_failed"
    KERNEL_EXECUTION_FAILED = "kernel_execution_failed"
    TILE_CHOICE_INVALID = "tile_choice_invalid"
    NONFINITE = "nonfinite"
    OUTPUT_ALIASING = "output_aliasing"


class KernelError(RuntimeError):
    """A graph operator refused before publishing a complete result."""

    def __init__(self, code: KernelErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
