"""Checked ordinary TensorPack bounds from authenticated model/workload inventories.

These are allocation/transport bounds, not admission of a numerical scenario. JSON
and small fixed-budget fixture readers keep their independent limits.
"""

from kamerton_python_shared.data_type.artifact_budgets import (
    ORDINARY_MAXIMUM_TENSOR_COUNT,
    graph_record_layout,
    record_extent,
    require_parameter_extent,
)

from kamerton_triton.configuration import (
    AdmittedConfiguration,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.cache.cache_inventory import cache_inventory
from kamerton_triton.optimizer.inventory import build_state_inventory
from kamerton_triton.optimizer.state_record_validation import optimizer_state_resource_budget
from kamerton_triton.tensorpack import ResourceBudget

from ._ordinary_errors import invalid

# Preserve the existing ordinary adapter's independent record-count ceiling.
# Payload/file bytes below are model-derived rather than a fixed ceiling.
__all__ = [
    "ORDINARY_MAXIMUM_TENSOR_COUNT",
    "artifact_budget",
    "optimizer_budget",
    "parameter_budget",
]


def parameter_budget(configuration: AdmittedConfiguration) -> ResourceBudget:
    """FP32 master/gradient layout, checked before materializing parameter descriptors."""
    try:
        require_parameter_extent(configuration.model_configuration)
    except ValueError as error:
        raise invalid(str(error)) from error
    return ResourceBudget(
        *record_extent(
            (item.name.canonical_name, ElementDataType.FP32.byte_count, item.shape.dimensions)
            for item in plan_parameter_shapes(configuration.model_configuration)
        )
    )


def optimizer_budget(configuration: AdmittedConfiguration) -> ResourceBudget:
    """Use the optimizer's existing exact persisted-state inventory and extent owner."""
    optimizer = configuration.optimizer_configuration
    if optimizer is None:
        raise invalid("optimizer state requires an optimizer configuration")
    parameter_budget(configuration)
    return optimizer_state_resource_budget(
        build_state_inventory(
            configuration.model_configuration,
            plan_parameter_shapes(configuration.model_configuration),
            optimizer.optimizer_variant,
        )
    )


def artifact_budget(configuration: AdmittedConfiguration, role: str) -> ResourceBudget:
    """Derive only this artifact's role, never the largest unrelated model member.

    Ordinary admission has already validated ordered step names. Their stored
    records retain the logical input/target name, independent of step ordinal.
    No declaration supplies an allocation bound.
    """
    if role in {"parameters", "gradient_snapshot", "next_parameters"}:
        return parameter_budget(configuration)
    if role in {"optimizer_state_tensorpack", "next_optimizer_state_tensorpack"}:
        return optimizer_budget(configuration)
    if role == "activation_cache":
        layout = [
            (item.name, item.dtype.byte_count, item.shape)
            for item in cache_inventory(configuration)
        ]
        layout.append(
            (
                "activation_cache.configuration",
                ElementDataType.UINT8.byte_count,
                (len(configuration.serialize()),),
            )
        )
        return ResourceBudget(*record_extent(layout))
    if role.startswith("step_"):
        role = role.rsplit("_", 1)[-1]
    return _graph_budget(configuration, role)


def _graph_budget(configuration: AdmittedConfiguration, role: str) -> ResourceBudget:
    """The exact logical source/output record layout for one admitted workload."""
    workload = configuration.require_workload()
    compute = ElementDataType(configuration.execution_configuration.storage_data_type.value)
    loss = None if workload.loss_identity is None else workload.loss_identity.value
    try:
        return ResourceBudget(
            *record_extent(
                graph_record_layout(
                    configuration.model_configuration,
                    workload.batch_size,
                    loss,
                    compute.byte_count,
                    role,
                )
            )
        )
    except ValueError as error:
        raise invalid(str(error)) from error
