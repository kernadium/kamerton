"""Runner composition for one atomic python_triton device-resident optimizer apply."""

from functools import partial

from kamerton_python_shared.optimizer.state.publication import (
    OptimizerStepAdoption,
)

from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton._internal.optimizer_step_adapter import (
    GradientRegistrySource,
    TorchOptimizerStepDeviceOperations,
)
from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.engine import EngineDevice, GradientRegistry, ParameterRegistry
from kamerton_triton.optimizer import (
    FreezeSelection,
    OptimizerState,
    OptimizerStepRequest,
    apply_step,
)
from kamerton_triton.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.state import _retained_parameter_views


def compose_optimizer_step(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    gradients: GradientRegistry,
    optimizer_state: OptimizerState,
    *,
    freeze_selection: FreezeSelection,
) -> tuple[ParameterRegistry, OptimizerState]:
    """Execute privately, then adopt one complete matching parameter/state generation."""

    result = apply_step(
        configuration,
        OptimizerStepRequest(
            parameter_source=ParameterRegistrySource(parameters),
            gradient_source=GradientRegistrySource(gradients),
            optimizer_state=optimizer_state,
            freeze_selection=freeze_selection,
        ),
        TorchOptimizerStepDeviceOperations(),
    )
    return OptimizerStepAdoption(
        lambda: plan_parameter_shapes(configuration.model_configuration),
        lambda plan, views, generation: ParameterRegistry._create(
            plan,
            views,
            generation,
            EngineDevice(parameters[0].tensor_view, parameters.device_operations),
        ),
        _retained_parameter_views,
        # Triton's constructor boundary translates the original fixed catch set, including
        # native RuntimeError-derived optimizer refusals, into RESULT_PUBLICATION_FAILED.
        (),
        partial(OptimizerStateError, OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED),
    ).adopt(result)


__all__ = ["compose_optimizer_step"]
