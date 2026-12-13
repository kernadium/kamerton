"""Configuration facade: exact values, canonical bytes, validation, and lazy shape planning."""

from .codec import (
    configuration_sha256,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from .errors import (
    ConfigurationError,
    InitializationInputError,
    InitializationRecordError,
    ModelConfigurationError,
    OptimizerConfigurationError,
    WorkloadConfigurationError,
)
from .initialization_input import (
    AuthenticatedInitializationInput,
    decode_initialization_input,
    initialization_input_bytes,
    initialization_input_sha256,
)
from .model import ModelConfiguration
from .model_identity import (
    MODEL_GRAPH_SEMANTICS_ID,
    MODEL_SHA256_PROJECTION_NAME,
    model_identity_bytes,
    model_sha256,
)
from .optimizer import OptimizerConfiguration, OptimizerVariant, OptimizerVariantPayload
from .optimizer_state_compatibility import (
    MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT,
    OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME,
    OptimizerStateCompatibility,
    derive_optimizer_state_compatibility,
    first_optimizer_state_compatibility_difference,
    optimizer_state_compatibility_bytes,
    optimizer_state_compatibility_document,
    optimizer_state_compatibility_from_document,
    optimizer_state_compatibility_sha256,
)
from .parameter_name import ParameterName
from .parameter_shapes import (
    GraphParameterRole,
    ParameterKind,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from .records import CONFIGURATION_CONTRACT_ID, ConfigurationRecord, ExecutionConfiguration
from .tensor_shape import TensorShape
from .workload import LossIdentity, WorkloadConfiguration

__all__ = [
    "CONFIGURATION_CONTRACT_ID",
    "MAXIMUM_OPTIMIZER_STATE_COMPATIBILITY_BYTE_COUNT",
    "MODEL_GRAPH_SEMANTICS_ID",
    "MODEL_SHA256_PROJECTION_NAME",
    "OPTIMIZER_STATE_COMPATIBILITY_PROJECTION_NAME",
    "AuthenticatedInitializationInput",
    "ConfigurationError",
    "ConfigurationRecord",
    "ExecutionConfiguration",
    "GraphParameterRole",
    "InitializationInputError",
    "InitializationRecordError",
    "LossIdentity",
    "ModelConfiguration",
    "ModelConfigurationError",
    "OptimizerConfiguration",
    "OptimizerConfigurationError",
    "OptimizerStateCompatibility",
    "OptimizerVariant",
    "OptimizerVariantPayload",
    "ParameterKind",
    "ParameterName",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "TensorShape",
    "WorkloadConfiguration",
    "WorkloadConfigurationError",
    "configuration_sha256",
    "decode_initialization_input",
    "derive_optimizer_state_compatibility",
    "first_optimizer_state_compatibility_difference",
    "initialization_input_bytes",
    "initialization_input_sha256",
    "model_identity_bytes",
    "model_sha256",
    "optimizer_state_compatibility_bytes",
    "optimizer_state_compatibility_document",
    "optimizer_state_compatibility_from_document",
    "optimizer_state_compatibility_sha256",
    "parse_configuration",
    "plan_parameter_shapes",
    "serialize_configuration",
    "validate_configuration",
]
