"""Runner composition for one atomic python_triton optimizer neuron reset."""

from dataclasses import dataclass
from typing import final

from kamerton_canonical.runner.protocol.initialization_record import decode_initialization_record
from kamerton_python_shared.optimizer.state.publication import ResetResultFields

from kamerton_triton._internal.optimizer_device_adapter import ParameterRegistrySource
from kamerton_triton._internal.optimizer_reset_adapter import (
    TorchOptimizerResetDeviceOperations,
)
from kamerton_triton.configuration import AdmittedConfiguration, plan_parameter_shapes
from kamerton_triton.engine import EngineDevice, ParameterRegistry
from kamerton_triton.optimizer import OptimizerStateAndLedger
from kamerton_triton.optimizer.errors import OptimizerStateError, OptimizerStateErrorCode
from kamerton_triton.optimizer.reset import (
    OptimizerResetPorts,
    OptimizerResetRequest,
    reset_state,
)
from kamerton_triton.optimizer.state import _retained_parameter_views
from kamerton_triton.runner.reset.optimizer_reset_material import (
    ResetAuthorityFields,
    optimizer_reset_material_provider,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class OptimizerResetPublication(ResetResultFields[ParameterRegistry, OptimizerStateAndLedger]):
    """Retain one matching engine/optimizer generation and its reset evidence."""


def compose_optimizer_reset(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    current: OptimizerStateAndLedger,
    request: OptimizerResetRequest,
    *,
    authority: ResetAuthorityFields,
) -> OptimizerResetPublication:
    """Execute privately, then atomically expose one fresh matching reset generation."""

    try:
        payload = configuration.serialize()
        if (
            authority.configuration_payload != payload
            or authority.configuration_byte_count != configuration.byte_count
            or authority.configuration_digest != configuration.configuration_sha256
        ):
            raise ValueError("reset authority differs from the target configuration")
        result = reset_state(
            configuration,
            ParameterRegistrySource(parameters),
            current,
            request,
            OptimizerResetPorts(
                initialization_record=decode_initialization_record(
                    authority.initialization_record_payload,
                    expected_byte_count=authority.initialization_record_byte_count,
                    expected_sha256=authority.initialization_record_digest,
                ),
                reset_material_provider=optimizer_reset_material_provider(authority=authority),
                device_operations=TorchOptimizerResetDeviceOperations(),
            ),
        )
        plan = plan_parameter_shapes(configuration.model_configuration)
        views = tuple(binding.tensor_view for binding in result.parameters.bindings)
        state = result.state_and_ledger.optimizer_state
        # The state product is a fresh external device anchor, so the new registry cannot
        # alias it. Replacing the generation makes every prior activation cache stale.
        next_parameters = ParameterRegistry._create(
            plan,
            views,
            result.parameters.parameter_generation_id,
            EngineDevice(
                state.cohort_ages.first_beta_product.tensor_view, parameters.device_operations
            ),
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
