"""JAX engine initialization, graph execution, and owned runtime types."""

from ._backward_result import BackwardResult
from .cache.activation_cache import (
    ActivationCache,
    BlockActivationCacheEntry,
    FinalNormalizationCacheEntry,
)
from .differentiation.autodiff_configuration import (
    JAX_GRAD_ROUTE_DISCLOSURE,
    backward_with_jax_grad,
)
from .errors import (
    EngineStateDumpError,
    EngineStateDumpErrorCode,
    EngineStateLoadError,
    EngineStateLoadErrorCode,
    GraphBackwardError,
    GraphBackwardErrorCode,
    GraphForwardError,
    GraphForwardErrorCode,
    ParameterInitializationError,
    ParameterInitializationErrorCode,
)
from .forward import ForwardResult, forward
from .parameters.gradient_registry import GradientRegistry, GradientRegistryEntry
from .parameters.initialization import initialize
from .parameters.parameter_registry import ParameterRegistry, ParameterRegistryEntry
from .parameters.state import EngineStateArtifact, EngineStateLoadResult
from .parameters.state_dump import dump_state
from .parameters.state_load import load_state
from .prediction.prediction_owner import (
    ResidentPredictionOwner,
    resident_forward_sequence_supported,
)
from .program_owner import ProgramOwner
from .training import backward

__all__ = [
    "JAX_GRAD_ROUTE_DISCLOSURE",
    "ActivationCache",
    "BackwardResult",
    "BlockActivationCacheEntry",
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
    "ParameterInitializationError",
    "ParameterInitializationErrorCode",
    "ParameterRegistry",
    "ParameterRegistryEntry",
    "ProgramOwner",
    "ResidentPredictionOwner",
    "backward",
    "backward_with_jax_grad",
    "dump_state",
    "forward",
    "initialize",
    "load_state",
    "resident_forward_sequence_supported",
]
