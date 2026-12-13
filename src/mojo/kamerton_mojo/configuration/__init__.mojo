"""Authenticated closed configuration values."""

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.identities import (
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
)
from kamerton_mojo.configuration.parameter_shape_plan import (
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.configuration.parameter_shapes import (
    GraphParameterRole,
    ParameterKind,
    ParameterName,
    ParameterShapeDescriptor,
    TensorShape,
)
from kamerton_mojo.configuration.records import (
    AuthenticatedInitializationInput,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.configuration.execution_records import (
    ExecutionConfiguration,
    ExecutionRoute,
)

# Callers import the parse, validate and serialize codec directly from its own
# modules, such as admission and serialization; this package does not re-export it.
