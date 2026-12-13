"""Closed typed parser for the Mojo configuration codec."""

from kamerton_mojo.configuration.canonical_json import (
    _CanonicalJsonCursor,
)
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


def _parse_execution(
    mut cursor: _CanonicalJsonCursor,
) raises ConfigurationError -> ExecutionConfiguration:
    cursor.expect('{"accumulation_dtype":')
    var accumulation_dtype = cursor.string_value()
    cursor.expect(',"backend_id":')
    var backend_id = cursor.string_value()
    cursor.expect(',"compute_dtype":')
    var compute_dtype = cursor.string_value()
    cursor.expect(',"configuration_id":')
    var configuration_id = cursor.string_value()
    cursor.expect(',"device_id":')
    var device_id = cursor.string_value()
    cursor.expect(',"engine_id":')
    var engine_id = cursor.string_value()
    cursor.expect(',"master_dtype":')
    var master_dtype = cursor.string_value()
    cursor.expect(',"materialization_permission":')
    var materialization_permission = cursor.string_value()
    cursor.expect(',"provider_id":')
    var provider_id = cursor.string_value()
    cursor.expect(',"storage_dtype":')
    var storage_dtype = cursor.string_value()
    cursor.expect(',"target_id":')
    var target_id = cursor.string_value()
    cursor.expect("}")
    return ExecutionConfiguration(
        engine_id,
        backend_id,
        provider_id,
        configuration_id,
        target_id,
        device_id,
        NumericDataType.from_identifier(master_dtype),
        NumericDataType.from_identifier(compute_dtype),
        NumericDataType.from_identifier(accumulation_dtype),
        NumericDataType.from_identifier(storage_dtype),
        materialization_permission,
    )


def _parse_model(
    mut cursor: _CanonicalJsonCursor,
) raises ConfigurationError -> ModelConfiguration:
    cursor.expect('{"block_count":')
    var block_count = cursor.integer_value()
    cursor.expect(',"input_width":')
    var input_width = cursor.integer_value()
    cursor.expect(',"intermediate_width":')
    var intermediate_width = cursor.integer_value()
    cursor.expect(',"model_width":')
    var model_width = cursor.integer_value()
    cursor.expect(',"output_bias":')
    var output_bias = cursor.boolean_value()
    cursor.expect(',"output_width":')
    var output_width = cursor.integer_value()
    cursor.expect(',"rms_epsilon":')
    var rms_epsilon = cursor.finite_number()
    cursor.expect("}")
    return ModelConfiguration(
        input_width,
        model_width,
        intermediate_width,
        block_count,
        output_width,
        output_bias,
        rms_epsilon,
    )


def _parse_workload(
    mut cursor: _CanonicalJsonCursor,
) raises ConfigurationError -> Optional[WorkloadConfiguration]:
    if cursor.starts_with("null"):
        cursor.expect("null")
        return Optional[WorkloadConfiguration]()
    cursor.expect('{"batch_size":')
    var batch_size = cursor.integer_value()
    cursor.expect(',"loss_identity":')
    var loss_identity = Optional[LossIdentity]()
    if cursor.starts_with("null"):
        cursor.expect("null")
    else:
        loss_identity = LossIdentity.from_identifier(cursor.string_value())
    cursor.expect("}")
    return Optional[WorkloadConfiguration](
        WorkloadConfiguration(batch_size, loss_identity)
    )


def _parse_optimizer(
    mut cursor: _CanonicalJsonCursor,
) raises ConfigurationError -> Optional[OptimizerConfiguration]:
    if cursor.starts_with("null"):
        cursor.expect("null")
        return Optional[OptimizerConfiguration]()
    cursor.expect('{"beta_one":')
    var beta_one = cursor.finite_number()
    cursor.expect(',"beta_two":')
    var beta_two = cursor.finite_number()
    cursor.expect(',"learning_rate":')
    var learning_rate = cursor.finite_number()
    cursor.expect(',"optimizer_epsilon":')
    var optimizer_epsilon = cursor.finite_number()
    cursor.expect(',"optimizer_variant":')
    var optimizer_variant = cursor.string_value()
    cursor.expect(',"variant_payload":{},"weight_decay":')
    var weight_decay = cursor.finite_number()
    cursor.expect("}")
    return Optional[OptimizerConfiguration](
        OptimizerConfiguration(
            OptimizerVariant.from_identifier(optimizer_variant),
            learning_rate,
            beta_one,
            beta_two,
            optimizer_epsilon,
            weight_decay,
        )
    )


def _parse_configuration_values(
    bytes: List[UInt8],
) raises ConfigurationError -> ConfigurationRecord:
    """Materialize the exact closed record after generic parsing."""
    var cursor = _CanonicalJsonCursor(bytes)
    cursor.expect('{"contract_id":')
    var contract_id = cursor.string_value()
    cursor.expect(',"execution_configuration":')
    var execution = _parse_execution(cursor)
    cursor.expect(',"model_configuration":')
    var model = _parse_model(cursor)
    cursor.expect(',"optimizer_configuration":')
    var optimizer = _parse_optimizer(cursor)
    cursor.expect(',"workload_configuration":')
    var workload = _parse_workload(cursor)
    cursor.expect("}")
    if not cursor.finished():
        raise ConfigurationError.syntax
    return ConfigurationRecord(
        contract_id, model, workload, optimizer, execution^
    )
