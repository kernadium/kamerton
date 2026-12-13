"""Stable typed IREE kernel failures; one owner and unchanged public identifiers."""

from __future__ import annotations

from enum import StrEnum


class KernelErrorCode(StrEnum):
    """Stable IREE-kernel failure identifiers."""

    RANK_MISMATCH = "rank_mismatch"
    DIMENSION_MISMATCH = "dimension_mismatch"
    SHARED_DIMENSION_MISMATCH = "shared_dimension_mismatch"
    SHAPE_MISMATCH = "shape_mismatch"
    EMPTY_SHAPE = "empty_shape"
    EXTENT_OVERFLOW = "extent_overflow"
    ELEMENT_COUNT_OVERFLOW = "element_count_overflow"
    CLASS_INDEX_OUT_OF_RANGE = "class_index_out_of_range"
    INVALID_EPSILON = "invalid_epsilon"
    UNSUPPORTED_VIEW_OR_DTYPE = "unsupported_view_or_dtype"
    UNSUPPORTED_SOURCE_DTYPE = "unsupported_source_dtype"
    UNSUPPORTED_DESTINATION_DTYPE = "unsupported_destination_dtype"
    UNSUPPORTED_VIEW = "unsupported_view"
    NONFINITE = "nonfinite"
    STALE_OR_MISSING_CACHE = "stale_or_missing_cache"
    RUNTIME_FAILURE = "runtime_failure"


class KernelError(RuntimeError):
    """Typed IREE-kernel failure."""

    def __init__(self, code: KernelErrorCode, message: str) -> None:
        self.code = code
        super().__init__(message)


class TargetIdentityNotObservedError(KernelError):
    """The route's own driver yielded no single device record with its exact raw identity.

    It keeps the runtime-failure code and message every caller already handles; the capability
    query alone answers it as the route's target_identity_observed predicate being false.
    """

    def __init__(self, message: str) -> None:
        super().__init__(KernelErrorCode.RUNTIME_FAILURE, message)
