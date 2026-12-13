"""Typed refusals for JAX kernel facade operations."""

from enum import StrEnum


class KernelErrorCode(StrEnum):
    """Stable residual-kernel refusal and execution identities."""

    RANK_MISMATCH = "rank_mismatch"
    DIMENSION_MISMATCH = "dimension_mismatch"
    INVALID_EPSILON = "invalid_epsilon"
    SHAPE_MISMATCH = "shape_mismatch"
    SHARED_DIMENSION_MISMATCH = "shared_dimension_mismatch"
    CLASS_INDEX_OUT_OF_RANGE = "class_index_out_of_range"
    EMPTY_SHAPE = "empty_shape"
    EXTENT_OVERFLOW = "extent_overflow"
    UNSUPPORTED_VIEW_OR_DTYPE = "unsupported_view_or_dtype"
    UNSUPPORTED_SOURCE_DTYPE = "unsupported_source_dtype"
    UNSUPPORTED_DESTINATION_DTYPE = "unsupported_destination_dtype"
    UNSUPPORTED_VIEW = "unsupported_view"
    DEVICE_MISMATCH = "device_mismatch"
    ROCM_DEVICE_REQUIRED = "rocm_device_required"
    CPU_DEVICE_REQUIRED = "cpu_device_required"
    NONFINITE = "nonfinite"
    KERNEL_EXECUTION_FAILED = "kernel_execution_failed"
    OUTPUT_ALIASING = "output_aliasing"
    STALE_OR_MISSING_CACHE = "stale_or_missing_cache"


class KernelError(RuntimeError):
    """A JAX operator refused without publishing a partial result."""

    def __init__(self, code: KernelErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code
