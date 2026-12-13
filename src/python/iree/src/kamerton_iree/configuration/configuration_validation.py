"""Current configuration contract records and codec, shared without numerical execution."""

from kamerton_canonical.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    serialize_configuration,
    validate_configuration,
)
from kamerton_canonical.configuration.optimizer import OptimizerVariantPayload
from kamerton_canonical.configuration.records import NumericDtype as NumericDataType
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant

__all__ = [
    "ConfigurationRecord",
    "ExecutionConfiguration",
    "NumericDataType",
    "OptimizerConfiguration",
    "OptimizerVariant",
    "OptimizerVariantPayload",
    "serialize_configuration",
    "validate_configuration",
]
