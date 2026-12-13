"""Triton engine initialization, graph execution, and owned runtime types."""

from ._materialization_capacity import (
    MaterializationLimit,
    device_capacity,
    known_host_parameter_bytes,
    query_host_limit,
    require_known_capacity,
)
from ._owned_tensor import EngineDevice, EngineDeviceOperations
from .cache.activation_cache import (
    ActivationCache,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
)
from .capability.capabilities import (
    DTypeCapability,
    EngineCapabilitySnapshot,
    InstructionMechanismKind,
    InstructionRoute,
    NativeMatrixTileShape,
    ProviderCapabilityPredicates,
)
from .capability.capability_probe import CapabilityProbeOperations
from .capability.capability_query import query_capabilities
from .errors import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    GraphBackwardError,
    GraphBackwardErrorCode,
    GraphForwardError,
    GraphForwardErrorCode,
    MaterializationCapacityError,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from .forward import ForwardResult, forward
from .parameters.gradient_registry import GradientRegistry, GradientRegistryEntry
from .parameters.initialization import initialize
from .parameters.parameter_registry import ParameterRegistry, ParameterRegistryEntry
from .parameters.state import (
    EngineStateArtifact,
    EngineStateLoadResult,
    authenticate_graph_parameters,
    load_state,
)
from .parameters.state_dump import capture_state, dump_state
from .prediction._prediction_owner import (
    ResidentPredictionOwner,
    resident_forward_sequence_supported,
)
from .prediction.prediction import PredictionResult, predict
from .training import BackwardResult, backward

__all__ = [
    "ActivationCache",
    "BackwardResult",
    "BlockActivationCacheEntry",
    "CapabilityProbeOperations",
    "DTypeCapability",
    "EngineCapabilitySnapshot",
    "EngineDevice",
    "EngineDeviceOperations",
    "EngineStateArtifact",
    "EngineStateDumpError",
    "EngineStateDumpErrorCode",
    "EngineStateLoadError",
    "EngineStateLoadErrorCode",
    "EngineStateLoadResult",
    "FinalNormalizationCacheEntry",
    "ForwardResult",
    "GradientRegistry",
    "GradientRegistryEntry",
    "GraphBackwardError",
    "GraphBackwardErrorCode",
    "GraphForwardError",
    "GraphForwardErrorCode",
    "InstructionMechanismKind",
    "InstructionRoute",
    "MaterializationCapacityError",
    "MaterializationLimit",
    "NativeMatrixTileShape",
    "ParameterInitializationError",
    "ParameterInitializationErrorCode",
    "ParameterRegistry",
    "ParameterRegistryEntry",
    "PredictionResult",
    "ProviderCapabilityPredicates",
    "ResidentPredictionOwner",
    "authenticate_graph_parameters",
    "backward",
    "capture_state",
    "device_capacity",
    "dump_state",
    "forward",
    "initialize",
    "known_host_parameter_bytes",
    "load_state",
    "predict",
    "query_capabilities",
    "query_host_limit",
    "require_known_capacity",
    "resident_forward_sequence_supported",
]
