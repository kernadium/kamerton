"""Typed refusals for atomic Triton engine operations."""

from enum import StrEnum

from kamerton_python_shared.graph.records import CodedEngineError


class ParameterInitializationErrorCode(StrEnum):
    """Stable reasons why no complete GPU parameter registry was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_INITIALIZATION_INPUT = "invalid_initialization_input"
    DEVICE_ANCHOR_AUTHENTICATION_FAILED = "device_anchor_authentication_failed"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    RANDOM_GENERATION_FAILED = "random_generation_failed"
    NONFINITE_VALUE = "nonfinite_value"
    ALLOCATION_FAILED = "allocation_failed"
    PLAN_MISMATCH = "plan_mismatch"
    OUTPUT_ALIASING = "output_aliasing"


class ParameterInitializationError(CodedEngineError[ParameterInitializationErrorCode]):
    """Refuse initialization without exposing a partial registry."""


class MaterializationCapacityError(ParameterInitializationError):
    """Known-byte runtime capacity refusal, distinct from an allocator failure."""

    def __init__(self, message: str) -> None:
        super().__init__(ParameterInitializationErrorCode.ALLOCATION_FAILED, message)


class EngineStateLoadErrorCode(StrEnum):
    """Stable reasons why no loaded GPU parameter registry was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_ARTIFACT = "invalid_artifact"
    DEVICE_ANCHOR_AUTHENTICATION_FAILED = "device_anchor_authentication_failed"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    TENSORPACK_AUTHENTICATION_FAILED = "tensorpack_authentication_failed"
    INVENTORY_MISMATCH = "inventory_mismatch"
    NONFINITE_VALUE = "nonfinite_value"
    PARAMETER_GENERATION_MISMATCH = "parameter_generation_mismatch"
    PARAMETER_FINGERPRINT_MISMATCH = "parameter_fingerprint_mismatch"
    ALLOCATION_FAILED = "allocation_failed"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"


class EngineStateLoadError(CodedEngineError[EngineStateLoadErrorCode]):
    """Refuse a checkpoint load without exposing a partial parameter registry."""


class EngineStateDumpErrorCode(StrEnum):
    """Stable reasons why no complete engine-state artifact was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    NONFINITE_VALUE = "nonfinite_value"
    BORROWED_VALUE_CHANGED = "borrowed_value_changed"
    PARAMETER_GENERATION_MISMATCH = "parameter_generation_mismatch"
    ALLOCATION_FAILED = "allocation_failed"
    TENSORPACK_PUBLICATION_FAILED = "tensorpack_publication_failed"


class EngineStateDumpError(CodedEngineError[EngineStateDumpErrorCode]):
    """Refuse a checkpoint dump without publishing a partial artifact."""


class GraphForwardErrorCode(StrEnum):
    """Stable reasons why no complete graph forward result was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    UNSUPPORTED_EXECUTION_ROUTE = "unsupported_execution_route"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    INVALID_BATCH_IDENTITY = "invalid_batch_identity"
    INVALID_INPUT = "invalid_input"
    INVALID_TARGET = "invalid_target"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    DEVICE_MISMATCH = "device_mismatch"
    CACHE_PUBLICATION_FAILED = "cache_publication_failed"
    BORROWED_VALUE_CHANGED = "borrowed_value_changed"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"


class GraphForwardError(CodedEngineError[GraphForwardErrorCode]):
    """Refuse graph execution without exposing partial output or activation state."""


class GraphBackwardErrorCode(StrEnum):
    """Stable reasons why no complete graph backward result was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    UNSUPPORTED_EXECUTION_ROUTE = "unsupported_execution_route"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    INVALID_FORWARD_RESULT = "invalid_forward_result"
    INVALID_TARGET = "invalid_target"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    DEVICE_MISMATCH = "device_mismatch"
    BORROWED_VALUE_CHANGED = "borrowed_value_changed"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"


class GraphBackwardError(CodedEngineError[GraphBackwardErrorCode]):
    """Refuse backward without consuming graph authority or exposing partial results."""
