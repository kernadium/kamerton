"""Backend-free configuration values for the IREE artifact projection."""

from .configuration_parser import (
    CONFIGURATION_CONTRACT_ID,
    parse_configuration,
)
from .configuration_validation import (
    ConfigurationRecord,
    ExecutionConfiguration,
    NumericDataType,
    OptimizerConfiguration,
    OptimizerVariant,
    OptimizerVariantPayload,
    serialize_configuration,
    validate_configuration,
)
from .parameter_shape_plan import (
    ConfigurationError,
    GraphParameterRole,
    LossIdentity,
    ModelConfiguration,
    ParameterKind,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)

__all__ = [
    "CONFIGURATION_CONTRACT_ID",
    "ConfigurationError",
    "ConfigurationRecord",
    "ExecutionConfiguration",
    "GraphParameterRole",
    "LossIdentity",
    "ModelConfiguration",
    "NumericDataType",
    "OptimizerConfiguration",
    "OptimizerVariant",
    "OptimizerVariantPayload",
    "ParameterKind",
    "ParameterName",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "TensorShape",
    "parse_configuration",
    "plan_parameter_shapes",
    "serialize_configuration",
    "validate_configuration",
]
