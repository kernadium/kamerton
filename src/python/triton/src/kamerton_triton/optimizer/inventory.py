"""Complete OPT-STATE-001 fresh-state inventory and raw initial patterns."""

import sys

from kamerton_python_shared.optimizer.state.inventory import (
    MomentInventoryFields,
    MomentStorageKind,
    OptimizerStateInventoryFields,
    ParameterMomentInventoryFields,
    StateInventoryFactory,
    StateTensorSpecFields,
)

from kamerton_triton.configuration import (
    ModelConfiguration,
    OptimizerVariant,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType

from .errors import OptimizerStateError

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
    optimizer_variant: OptimizerVariant,
) -> OptimizerStateInventory:
    """Preflight every state tensor and uniform bit pattern before allocation."""

    return _STATE_INVENTORY_FACTORY.build_checked((model, parameter_plan, optimizer_variant))


def known_state_materialization_extent(
    model: ModelConfiguration, optimizer_variant: OptimizerVariant
) -> tuple[int, int]:
    """Constant-work payload and SHALLOW inventory metadata, before full expansion."""
    plan = plan_parameter_shapes(model)
    pointer_slot = sys.getsizeof((None,)) - sys.getsizeof(())

    def extent(index: int) -> tuple[int, int]:
        descriptor = plan[index]
        first = _STATE_INVENTORY_FACTORY.moment(descriptor, "first_moment", optimizer_variant)
        second = _STATE_INVENTORY_FACTORY.moment(descriptor, "second_moment", optimizer_variant)
        parameter = _STATE_INVENTORY_FACTORY.parameter(descriptor, first, second)
        payload, metadata = 0, sys.getsizeof(parameter) + sys.getsizeof(descriptor) + pointer_slot
        for moment in (first, second):
            metadata += sys.getsizeof(moment) + sys.getsizeof(moment.tensors)
            for spec in moment.tensors:
                payload += spec.byte_extent
                metadata += sys.getsizeof(spec) + sys.getsizeof(spec.canonical_name)
        return payload, metadata

    terminal = 1 + 4 * model.block_count
    indices = [(0, 1), (terminal, 1), (terminal + 1, 1)]
    if model.output_bias:
        indices.append((terminal + 2, 1))
    indices.extend((index, model.block_count) for index in (1, 2, 3, 4))
    # The persisted count is also native retained scalar state; no numerical
    # formula or q8 eligibility is duplicated outside its existing factory.
    payload, metadata = ElementDataType.UINT64.byte_count, 0
    for index, copies in indices:
        data, objects = extent(index)
        payload += copies * data
        metadata += copies * objects
    for spec in _STATE_INVENTORY_FACTORY.cohort_products(model):
        payload += spec.byte_extent
        metadata += sys.getsizeof(spec)
    return payload, metadata


__all__ = [
    "MomentInventory",
    "MomentStorageKind",
    "OptimizerStateInventory",
    "ParameterMomentInventory",
    "StateTensorSpec",
    "build_state_inventory",
    "known_state_materialization_extent",
]
