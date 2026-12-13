"""Runner composition for the python_triton optimizer-owned device-operation port."""

from kamerton_triton._internal.optimizer_device_adapter import (
    ParameterRegistrySource,
    TorchOptimizerDeviceOperations,
)
from kamerton_triton.configuration import AdmittedConfiguration
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.optimizer import OptimizerState, create_state


def compose_optimizer_state(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
) -> OptimizerState:
    """Wire the engine registry and adapter without interpreting optimizer semantics."""

    return create_state(
        configuration,
        ParameterRegistrySource(parameters),
        TorchOptimizerDeviceOperations(),
    )


__all__ = ["compose_optimizer_state"]
