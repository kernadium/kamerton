"""Exact per-role bounds from the authenticated JAX model and native inventories."""

from kamerton_canonical.tensorpack import TensorPackResourceBudget
from kamerton_python_shared.data_type.artifact_budgets import (
    graph_record_layout,
    record_budget,
    require_parameter_extent,
)

from kamerton_jax.configuration import (
    ConfigurationRecord,
    plan_parameter_shapes,
    serialize_configuration,
)
from kamerton_jax.data_type import ElementDataType
from kamerton_jax.engine.cache.cache_persistence import cache_inventory
from kamerton_jax.optimizer.errors import OptimizerStateError
from kamerton_jax.optimizer.inventory import build_state_inventory
from kamerton_jax.optimizer.persistence_codec import optimizer_state_resource_budget


def parameter_budget(configuration: ConfigurationRecord) -> TensorPackResourceBudget:
    require_parameter_extent(configuration.model_configuration)
    return record_budget(
        (item.name.canonical_name, ElementDataType.FP32.byte_count, item.shape.dimensions)
        for item in plan_parameter_shapes(configuration.model_configuration)
    )


def artifact_budget(configuration: ConfigurationRecord, role: str) -> TensorPackResourceBudget:
    """A declaration cannot enlarge any role's codec-checked extent."""
    if role in {"parameters", "gradient_snapshot", "next_parameters", "initial_parameters"}:
        return parameter_budget(configuration)
    if role in {
        "optimizer_state_tensorpack",
        "next_optimizer_state_tensorpack",
        "initial_optimizer_state_tensorpack",
    }:
        optimizer = configuration.optimizer_configuration
        if optimizer is None:
            raise ValueError("optimizer state requires an explicit optimizer configuration")
        require_parameter_extent(configuration.model_configuration)
        try:
            inventory = build_state_inventory(
                configuration.model_configuration,
                plan_parameter_shapes(configuration.model_configuration),
                optimizer.optimizer_variant,
            )
        except OptimizerStateError as error:
            raise ValueError(str(error)) from error
        return optimizer_state_resource_budget(inventory)
    if role == "activation_cache":
        layout = [
            (item.name, item.dtype.byte_count, item.shape)
            for item in cache_inventory(configuration)
        ]
        layout.append(
            ("activation_cache.configuration", 1, (len(serialize_configuration(configuration)),))
        )
        return record_budget(layout)
    workload = configuration.workload_configuration
    if workload is None:
        raise ValueError("graph artifact requires an explicit workload")
    dtype = ElementDataType(configuration.execution_configuration.storage_dtype)
    return record_budget(
        graph_record_layout(
            configuration.model_configuration,
            workload.batch_size,
            workload.loss_identity,
            dtype.byte_count,
            role,
        )
    )
