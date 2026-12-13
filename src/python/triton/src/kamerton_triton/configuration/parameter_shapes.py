"""Plan Triton's admitted model through the designated GRAPH-001 parameter-shape inventory."""

from kamerton_canonical.configuration import ConfigurationError, ParameterShapePlan
from kamerton_canonical.configuration import (
    plan_parameter_shapes as shared_plan_parameter_shapes,
)

from .records import ModelConfiguration


def plan_parameter_shapes(model_configuration: ModelConfiguration) -> ParameterShapePlan:
    """Return the shared lazy descriptor plan of one exact admitted Triton model."""

    if type(model_configuration) is not ModelConfiguration:
        raise ConfigurationError("model_configuration must be an exact ModelConfiguration")
    try:
        canonical_model = model_configuration._to_canonical()
    except AttributeError as error:
        raise ConfigurationError(
            "model_configuration is an incomplete forged exact-type value"
        ) from error
    return shared_plan_parameter_shapes(canonical_model)


__all__ = ["plan_parameter_shapes"]
