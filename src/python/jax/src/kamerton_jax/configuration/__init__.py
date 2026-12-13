"""Shared Python-family authenticated configuration admission facade."""

from kamerton_canonical.configuration import (
    ConfigurationError,
    ConfigurationRecord,
    ModelConfiguration,
    ModelConfigurationError,
    OptimizerConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    WorkloadConfiguration,
    parse_configuration,
    plan_parameter_shapes,
    serialize_configuration,
    validate_configuration,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

__all__ = [
    "ConfigurationError",
    "ConfigurationRecord",
    "ModelConfiguration",
    "ModelConfigurationError",
    "OptimizerConfiguration",
    "OptimizerVariant",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "TensorShape",
    "WorkloadConfiguration",
    "parse_configuration",
    "plan_parameter_shapes",
    "serialize_configuration",
    "validate_configuration",
]
