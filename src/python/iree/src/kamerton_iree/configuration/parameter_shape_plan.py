"""One shared GRAPH-001 architecture/inventory representation, without execution."""

from kamerton_canonical.configuration import (
    ConfigurationError,
    ModelConfiguration,
    ParameterName,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_canonical.configuration.parameter_shapes import GraphParameterRole, ParameterKind
from kamerton_canonical.configuration.workload import LossIdentity

__all__ = [
    "ConfigurationError",
    "GraphParameterRole",
    "LossIdentity",
    "ModelConfiguration",
    "ParameterKind",
    "ParameterName",
    "ParameterShapeDescriptor",
    "ParameterShapePlan",
    "TensorShape",
    "plan_parameter_shapes",
]
