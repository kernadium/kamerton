"""Typed refusals for python_jax engine-owned parameter initialization."""

from enum import StrEnum

from kamerton_python_shared.graph.records import CodedEngineError


class ParameterInitializationErrorCode(StrEnum):
    """Stable identities for atomic engine.initialize refusal."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_INITIALIZATION_INPUT = "invalid_initialization_input"
    DEVICE_ANCHOR_AUTHENTICATION_FAILED = "device_anchor_authentication_failed"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    CPU_DEVICE_UNAVAILABLE = "cpu_device_unavailable"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    RANDOM_GENERATION_FAILED = "random_generation_failed"
    ALLOCATION_FAILED = "allocation_failed"
    PLAN_MISMATCH = "plan_mismatch"
    OUTPUT_ALIASING = "output_aliasing"


class ParameterInitializationError(CodedEngineError[ParameterInitializationErrorCode]):
    """Initialization refused before a partial registry could be published."""


class EngineStateDumpErrorCode(StrEnum):
    """Stable reasons why engine.dump_state published no parameter artifact."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    NONFINITE_VALUE = "nonfinite_value"
    PARAMETER_GENERATION_MISMATCH = "parameter_generation_mismatch"
    ALLOCATION_FAILED = "allocation_failed"
    TENSORPACK_PUBLICATION_FAILED = "tensorpack_publication_failed"


class EngineStateDumpError(CodedEngineError[EngineStateDumpErrorCode]):
    """Refuse parameter-state serialization without publishing partial bytes."""


class EngineStateLoadErrorCode(StrEnum):
    """Stable reasons why no loaded JAX parameter registry was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_ARTIFACT = "invalid_artifact"
    DEVICE_ANCHOR_AUTHENTICATION_FAILED = "device_anchor_authentication_failed"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    CPU_DEVICE_UNAVAILABLE = "cpu_device_unavailable"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    TENSORPACK_AUTHENTICATION_FAILED = "tensorpack_authentication_failed"
    INVENTORY_MISMATCH = "inventory_mismatch"
    NONFINITE_VALUE = "nonfinite_value"
    PARAMETER_FINGERPRINT_MISMATCH = "parameter_fingerprint_mismatch"
    ALLOCATION_FAILED = "allocation_failed"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"


class EngineStateLoadError(CodedEngineError[EngineStateLoadErrorCode]):
    """Refuse checkpoint loading without exposing a partial parameter registry."""


class GraphForwardErrorCode(StrEnum):
    """Stable reasons why no complete graph-forward result was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    UNSUPPORTED_EXECUTION_ROUTE = "unsupported_execution_route"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    INVALID_BATCH_IDENTITY = "invalid_batch_identity"
    INVALID_INPUT = "invalid_input"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    CPU_DEVICE_UNAVAILABLE = "cpu_device_unavailable"
    DEVICE_MISMATCH = "device_mismatch"
    CACHE_PUBLICATION_FAILED = "cache_publication_failed"


class GraphForwardError(CodedEngineError[GraphForwardErrorCode]):
    """Refuse graph execution without exposing partial output or activation state."""


class GraphBackwardErrorCode(StrEnum):
    """Stable reasons why no complete graph-backward result was published."""

    INVALID_CONFIGURATION = "invalid_configuration"
    UNSUPPORTED_EXECUTION_ROUTE = "unsupported_execution_route"
    INVALID_PARAMETER_REGISTRY = "invalid_parameter_registry"
    INVALID_FORWARD_RESULT = "invalid_forward_result"
    INVALID_TARGET = "invalid_target"
    GPU_DEVICE_UNAVAILABLE = "gpu_device_unavailable"
    CPU_DEVICE_UNAVAILABLE = "cpu_device_unavailable"
    DEVICE_MISMATCH = "device_mismatch"
    BORROWED_VALUE_CHANGED = "borrowed_value_changed"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"


class GraphBackwardError(CodedEngineError[GraphBackwardErrorCode]):
    """Refuse backward without consuming graph authority or exposing partial results."""
