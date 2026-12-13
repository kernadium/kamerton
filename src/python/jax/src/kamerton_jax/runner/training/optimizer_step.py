"""Runner composition for one atomic python_jax device-resident optimizer apply."""

from functools import partial

from kamerton_python_shared.optimizer.state.publication import (
    OptimizerStepAdoption,
)

from kamerton_jax._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_jax._internal.optimizer_step_adapter import (
    GradientRegistrySource,
    JaxOptimizerStepDeviceOperations,
)
from kamerton_jax.configuration import ConfigurationRecord, plan_parameter_shapes
from kamerton_jax.engine import GradientRegistry, ParameterRegistry
from kamerton_jax.optimizer import OptimizerState, OptimizerStepRequest, apply_step
from kamerton_jax.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.optimizer.freeze import ALL_COHORTS_ACTIVE, FreezeSelection
from kamerton_jax.optimizer.state import _retained_parameter_views


def compose_optimizer_step(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    gradients: GradientRegistry,
    optimizer_state: OptimizerState,
    *,
    freeze_selection: FreezeSelection = ALL_COHORTS_ACTIVE,
) -> tuple[ParameterRegistry, OptimizerState]:
    """Execute privately, then adopt one complete matching parameter/state generation."""

    result = apply_step(
        configuration,
        OptimizerStepRequest(
            ParameterRegistrySource(parameters),
            GradientRegistrySource(gradients),
            optimizer_state,
            freeze_selection,
        ),
        JaxOptimizerStepDeviceOperations(),
    )
    return OptimizerStepAdoption(
        lambda: plan_parameter_shapes(configuration.model_configuration),
        lambda plan, views, generation: ParameterRegistry._create(
            plan,
            views,
            generation,
            result.optimizer_state.cohort_ages.first_beta_product.tensor_view,
        ),
        _retained_parameter_views,
        # JAX's admitted optimizer refusal is retained; constructor failures are translated.
        (OptimizerStateError,),
        partial(OptimizerStateError, OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED),
    ).adopt(result)


__all__ = ["compose_optimizer_step"]
