"""Engine facade: graph execution, activation-cache lifecycle, and registries."""

from .activation_cache import ActivationRecord, BlockActivationRecord
from .inference import (
    CachedForwardRequest,
    ForwardEvaluation,
    ForwardEvaluationRequest,
    ForwardNumericRequest,
    ForwardResult,
    evaluate_forward,
    forward,
)
from .initialization import (
    NeuronResetSliceAddress,
    NeuronResetWeightSlices,
    initialize_parameters,
    materialize_neuron_reset_weights,
    random_matrix_ordinal,
)
from .registry import (
    GradientRegistry,
    ParameterKind,
    ParameterRole,
    ParameterSpec,
    block_prefix,
    parameter_fingerprint,
    parameter_specs,
    validate_parameters,
)
from .training import BackwardRequest, BackwardResult, backward

__all__ = [
    "ActivationRecord",
    "BackwardRequest",
    "BackwardResult",
    "BlockActivationRecord",
    "CachedForwardRequest",
    "ForwardEvaluation",
    "ForwardEvaluationRequest",
    "ForwardNumericRequest",
    "ForwardResult",
    "GradientRegistry",
    "NeuronResetSliceAddress",
    "NeuronResetWeightSlices",
    "ParameterKind",
    "ParameterRole",
    "ParameterSpec",
    "backward",
    "block_prefix",
    "evaluate_forward",
    "forward",
    "initialize_parameters",
    "materialize_neuron_reset_weights",
    "parameter_fingerprint",
    "parameter_specs",
    "random_matrix_ordinal",
    "validate_parameters",
]
