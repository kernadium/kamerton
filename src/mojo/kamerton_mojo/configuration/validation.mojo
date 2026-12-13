"""Exact typed configuration-validation facade operation."""

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.identities import (
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
)
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.configuration.execution_records import (
    ExecutionConfiguration,
)
from kamerton_mojo.configuration.records import (
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)


def _validate_configuration_records(
    contract_id: String,
    model: ModelConfiguration,
    workload: Optional[WorkloadConfiguration],
    optimizer: Optional[OptimizerConfiguration],
    var execution: ExecutionConfiguration,
) raises ConfigurationError -> ConfigurationRecord:
    """Reauthenticate typed records for family-internal fixture construction."""
    var validated_model = ModelConfiguration(
        Int64(model.input_width()),
        Int64(model.model_width()),
        Int64(model.intermediate_width()),
        Int64(model.block_count()),
        Int64(model.output_width()),
        model.output_bias(),
        model.rms_epsilon(),
    )
    var validated_workload = Optional[WorkloadConfiguration]()
    if workload:
        var value = workload.value()
        var loss_identity = Optional[LossIdentity]()
        if value.has_loss_identity():
            loss_identity = LossIdentity(value.loss_identity()._code)
        validated_workload = WorkloadConfiguration(
            Int64(value.batch_size()), loss_identity
        )
    var validated_optimizer = Optional[OptimizerConfiguration]()
    if optimizer:
        var value = optimizer.value()
        validated_optimizer = OptimizerConfiguration(
            OptimizerVariant(value.optimizer_variant()._code),
            Float64(value.learning_rate()),
            Float64(value.beta_one()),
            Float64(value.beta_two()),
            Float64(value.optimizer_epsilon()),
            Float64(value.weight_decay()),
        )
    var route = execution.route()
    var validated_execution = ExecutionConfiguration(
        route.engine_id(),
        route.backend_id(),
        route.provider_id(),
        route.configuration_id(),
        route.target_id(),
        route.device_id(),
        NumericDataType(execution.master_data_type()._code),
        NumericDataType(execution.compute_data_type()._code),
        NumericDataType(execution.accumulation_data_type()._code),
        NumericDataType(execution.storage_data_type()._code),
        execution.materialization_permission(),
    )
    return ConfigurationRecord(
        contract_id,
        validated_model,
        validated_workload,
        validated_optimizer,
        validated_execution^,
    )
