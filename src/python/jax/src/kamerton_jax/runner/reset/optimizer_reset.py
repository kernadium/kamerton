"""Runner composition for one atomic python_jax optimizer neuron reset."""

from dataclasses import dataclass
from typing import final

from kamerton_canonical.runner.protocol.initialization_record import InitializationRecord
from kamerton_python_shared.optimizer.state.publication import ResetResultFields

from kamerton_jax._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_jax._internal.optimizer_reset_adapter import (
    JaxOptimizerResetDeviceOperations,
)
from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
)
from kamerton_jax.engine import ParameterRegistry
from kamerton_jax.optimizer import (
    OptimizerResetPorts,
    OptimizerResetRequest,
    OptimizerStateAndLedger,
    reset_state,
)
from kamerton_jax.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_jax.optimizer.state import _retained_parameter_views

from .optimizer_reset_material import optimizer_reset_material_provider


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetPublication(ResetResultFields[ParameterRegistry, OptimizerStateAndLedger]):
    """Retain one matching engine/optimizer generation and reset evidence."""


def compose_optimizer_reset(
    configuration: ConfigurationRecord,
    parameters: ParameterRegistry,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    *,
    initialization_record: InitializationRecord,
) -> OptimizerResetPublication:
    """Execute privately, then atomically expose a matching reset generation."""

    try:
        result = reset_state(
            configuration,
            ParameterRegistrySource(parameters),
            current,
            request,
            OptimizerResetPorts(
                initialization_record=initialization_record,
                reset_material_provider=optimizer_reset_material_provider(
                    configuration,
                    initialization_record,
                ),
                device_operations=JaxOptimizerResetDeviceOperations(),
            ),
        )
        plan = plan_parameter_shapes(configuration.model_configuration)
        views = tuple(binding.tensor_view for binding in result.parameters.bindings)
        state = result.state_and_ledger.optimizer_state
        # The state product is a distinct external device anchor. Publishing the
        # new generation makes every prior activation cache structurally stale.
        next_parameters = ParameterRegistry._create(
            plan,
            views,
            result.parameters.parameter_generation_id,
            state.cohort_ages.first_beta_product.tensor_view,
        )
        return OptimizerResetPublication(
            **result.checked_publication_arguments(
                next_parameters, views, state, _retained_parameter_views
            )
        )
    except OptimizerStateError:
        raise
    except (AttributeError, MemoryError, RuntimeError, TypeError, ValueError) as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.RESULT_PUBLICATION_FAILED,
            "runner could not atomically adopt the complete optimizer reset",
        ) from error


__all__ = ["OptimizerResetPublication", "compose_optimizer_reset"]
