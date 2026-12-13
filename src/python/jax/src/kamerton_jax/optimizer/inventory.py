"""Complete OPT-STATE-001 fresh-state inventory and initial bit patterns."""

from kamerton_python_shared.optimizer.state.inventory import (
    MomentInventoryFields,
    MomentStorageKind,
    OptimizerStateInventoryFields,
    ParameterMomentInventoryFields,
    StateInventoryFactory,
    StateTensorSpecFields,
)

from kamerton_jax.configuration import (
    ModelConfiguration,
    OptimizerVariant,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
)
from kamerton_jax.data_type import ElementDataType

from .errors import OptimizerStateError, OptimizerStateErrorCode

# Private unsealed inventory records have no nominal dispatch or persisted class identity.
# Native shapes/dtypes remain concrete; execution, admission and sealed state remain native.
StateTensorSpec = StateTensorSpecFields[TensorShape, ElementDataType]
MomentInventory = MomentInventoryFields[StateTensorSpec]
ParameterMomentInventory = ParameterMomentInventoryFields[ParameterShapeDescriptor, MomentInventory]
OptimizerStateInventory = OptimizerStateInventoryFields[ParameterMomentInventory, StateTensorSpec]


_STATE_INVENTORY_FACTORY = StateInventoryFactory.for_metadata(
    (ModelConfiguration, ParameterShapeDescriptor, TensorShape),
    (ElementDataType.FP32, ElementDataType.UINT8),
    OptimizerStateError,
)


def build_state_inventory(
    model: ModelConfiguration,
    parameter_plan: ParameterShapePlan,
    optimizer_variant: str,
) -> OptimizerStateInventory:
    """Preflight every state tensor and raw fill before device allocation."""

    try:
        variant = OptimizerVariant(optimizer_variant)
    except ValueError as error:
        raise OptimizerStateError(
            OptimizerStateErrorCode.INVALID_CONFIGURATION,
            "optimizer variant is outside the operative state contract",
        ) from error
    return _STATE_INVENTORY_FACTORY.build_checked((model, parameter_plan, variant))


__all__ = [
    "MomentInventory",
    "MomentStorageKind",
    "OptimizerStateInventory",
    "ParameterMomentInventory",
    "StateTensorSpec",
    "build_state_inventory",
]
