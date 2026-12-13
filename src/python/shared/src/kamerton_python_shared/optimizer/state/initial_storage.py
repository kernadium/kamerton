"""The logical AdamW32 state before any application of the optimizer."""

import math
from dataclasses import dataclass

from kamerton_canonical.configuration import (
    ModelConfiguration,
    ParameterShapeDescriptor,
    plan_parameter_shapes,
)
from kamerton_canonical.tensorpack import (
    TensorDType,
    TensorPackResourceBudget,
    TensorRecord,
    encode_tensor_records,
)
from kamerton_python_shared.configuration.metadata import ParameterShape
from kamerton_python_shared.data_type.artifact_budgets import (
    record_budget,
    require_parameter_extent,
)
from kamerton_python_shared.host_capacity import query_host_limit, require_host_capacity
from kamerton_python_shared.optimizer.state.inventory import (
    StateInventoryFactory,
    StateTensorSpecFields,
)
from kamerton_python_shared.optimizer.state.variant import OptimizerVariant


@dataclass(frozen=True, slots=True)
class _InitialTensorShape:
    dimensions: tuple[int, ...]

    @property
    def checked_element_count(self) -> int:
        return math.prod(self.dimensions, start=1)


def fresh_adamw_layout(
    model: ModelConfiguration,
) -> tuple[
    tuple[StateTensorSpecFields[ParameterShape, TensorDType], ...], TensorPackResourceBudget
]:
    """Use the same typed inventory and allocation limit when writing or reading a fresh pack."""
    require_parameter_extent(model)
    factory = StateInventoryFactory.for_metadata(
        (ModelConfiguration, ParameterShapeDescriptor, _InitialTensorShape),
        (TensorDType.FP32, TensorDType.UINT8),
        lambda _code, detail: ValueError(detail),
    )
    inventory = factory.build_checked(
        (model, plan_parameter_shapes(model), OptimizerVariant.ADAMW32)
    )
    counter = StateTensorSpecFields[ParameterShape, TensorDType](
        "optimizer_state.update_count", _InitialTensorShape(()), TensorDType.UINT64, 0
    )
    specs: tuple[StateTensorSpecFields[ParameterShape, TensorDType], ...] = (
        *inventory.tensor_specs(),
        counter,
    )
    budget = record_budget(
        (spec.canonical_name, spec.element_dtype.byte_count, spec.shape.dimensions)
        for spec in specs
    )
    return specs, budget


def initial_adamw_pack(model: ModelConfiguration) -> bytes:
    """Serialize the specified initial bit patterns; this never represents a trained checkpoint."""
    specs, budget = fresh_adamw_layout(model)
    require_host_capacity(
        2 * budget.maximum_file_byte_count, "initial optimizer state", query_host_limit
    )
    records = (
        TensorRecord(
            name=spec.canonical_name,
            dtype=spec.element_dtype,
            shape=spec.shape.dimensions,
            payload=spec.fill_storage_bits.to_bytes(spec.element_dtype.byte_count, "little")
            * spec.shape.checked_element_count,
        )
        for spec in specs
    )
    return encode_tensor_records(records, budget)
