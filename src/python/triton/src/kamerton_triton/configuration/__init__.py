"""Authenticated closed-schema configuration leaf."""

from kamerton_canonical.configuration import (
    ConfigurationError,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
)

from .codec import (
    AdmittedConfiguration,
    parse_configuration,
    serialize_configuration,
    validate_configuration,
)
from .identities import LossIdentity, NumericDataType, OptimizerVariant
from .parameter_shapes import plan_parameter_shapes
from .records import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)

__all__ = [
    "AdmittedConfiguration",
    "ConfigurationError",
    "ConfigurationRecord",
    "ExecutionConfiguration",
    "LossIdentity",
    "ModelConfiguration",
    "NumericDataType",
    "OptimizerConfiguration",
    "OptimizerVariant",
    "ParameterName",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "TensorShape",
    "WorkloadConfiguration",
    "parse_configuration",
    "plan_parameter_shapes",
    "serialize_configuration",
    "validate_configuration",
]
