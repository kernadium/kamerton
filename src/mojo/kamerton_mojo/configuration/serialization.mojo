"""Canonical JSON emission for the Mojo configuration codec."""

from std.collections import List

from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.configuration.records import (
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.ryu_js_formatter_ffi import (
    RyuJsFormatterError,
    _format_canonical_number,
)
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)


def _append_text(mut output: List[UInt8], value: String):
    output.extend(value.as_bytes())


def _append_string_field(mut output: List[UInt8], name: String, value: String):
    _append_text(output, '"' + name + '":"' + value + '"')


def _format_configuration_number(
    value: Float64,
) raises ConfigurationError -> String:
    """Map the exact approved formatter seam into config's typed errors."""
    try:
        return _format_canonical_number(value)
    except error:
        if error == RyuJsFormatterError.nonfinite:
            raise ConfigurationError.semantic
        raise ConfigurationError.authentication


def _append_number_field(
    mut output: List[UInt8], name: String, value: Float64
) raises ConfigurationError:
    _append_text(output, '"' + name + '":')
    _append_text(output, _format_configuration_number(value))


def _append_integer_field(mut output: List[UInt8], name: String, value: Int32):
    _append_text(output, '"' + name + '":' + String(value))


def _append_execution(
    mut output: List[UInt8], configuration: ConfigurationRecord
) raises ConfigurationError:
    var value = configuration.execution_configuration()
    var route = value.route()
    _append_text(output, '"execution_configuration":{')
    _append_string_field(
        output,
        "accumulation_dtype",
        value.accumulation_data_type().identifier(),
    )
    _append_text(output, ",")
    _append_string_field(output, "backend_id", route.backend_id())
    _append_text(output, ",")
    _append_string_field(
        output, "compute_dtype", value.compute_data_type().identifier()
    )
    _append_text(output, ",")
    _append_string_field(output, "configuration_id", route.configuration_id())
    _append_text(output, ",")
    _append_string_field(output, "device_id", route.device_id())
    _append_text(output, ",")
    _append_string_field(output, "engine_id", route.engine_id())
    _append_text(output, ",")
    _append_string_field(
        output, "master_dtype", value.master_data_type().identifier()
    )
    _append_text(output, ",")
    _append_string_field(
        output, "materialization_permission", value.materialization_permission()
    )
    _append_text(output, ",")
    _append_string_field(output, "provider_id", route.provider_id())
    _append_text(output, ",")
    _append_string_field(
        output, "storage_dtype", value.storage_data_type().identifier()
    )
    _append_text(output, ",")
    _append_string_field(output, "target_id", route.target_id())
    _append_text(output, "}")


def _append_model(
    mut output: List[UInt8], configuration: ConfigurationRecord
) raises ConfigurationError:
    var value = configuration.model_configuration()
    _append_text(output, '"model_configuration":{')
    _append_integer_field(output, "block_count", value.block_count())
    _append_text(output, ",")
    _append_integer_field(output, "input_width", value.input_width())
    _append_text(output, ",")
    _append_integer_field(
        output, "intermediate_width", value.intermediate_width()
    )
    _append_text(output, ",")
    _append_integer_field(output, "model_width", value.model_width())
    _append_text(
        output,
        ',"output_bias":true,' if value.output_bias() else ',"output_bias":false,',
    )
    _append_integer_field(output, "output_width", value.output_width())
    _append_text(output, ",")
    _append_number_field(output, "rms_epsilon", value.rms_epsilon())
    _append_text(output, "}")


def _append_optimizer(
    mut output: List[UInt8], configuration: ConfigurationRecord
) raises ConfigurationError:
    if not configuration.has_optimizer_configuration():
        _append_text(output, '"optimizer_configuration":null')
        return
    _append_text(output, '"optimizer_configuration":{')
    var value = configuration.optimizer_configuration()
    _append_number_field(output, "beta_one", Float64(value.beta_one()))
    _append_text(output, ",")
    _append_number_field(output, "beta_two", Float64(value.beta_two()))
    _append_text(output, ",")
    _append_number_field(
        output, "learning_rate", Float64(value.learning_rate())
    )
    _append_text(output, ",")
    _append_number_field(
        output, "optimizer_epsilon", Float64(value.optimizer_epsilon())
    )
    _append_text(output, ",")
    _append_string_field(
        output, "optimizer_variant", value.optimizer_variant().identifier()
    )
    _append_text(output, ',"variant_payload":{},')
    _append_number_field(output, "weight_decay", Float64(value.weight_decay()))
    _append_text(output, "}")


def _append_workload_value(
    mut output: List[UInt8], value: WorkloadConfiguration
) raises ConfigurationError:
    _append_text(output, '{"batch_size":')
    _append_text(output, String(value.batch_size()))
    _append_text(output, ',"loss_identity":')
    if value.has_loss_identity():
        _append_text(output, '"' + value.loss_identity().identifier() + '"')
    else:
        _append_text(output, "null")
    _append_text(output, "}")


def _append_workload(
    mut output: List[UInt8], configuration: ConfigurationRecord
) raises ConfigurationError:
    _append_text(output, '"workload_configuration":')
    if not configuration.has_workload_configuration():
        _append_text(output, "null")
        return
    _append_workload_value(output, configuration.workload_configuration())


def serialize_configuration(
    configuration: ConfigurationRecord,
) raises ConfigurationError -> List[UInt8]:
    """Return fresh exact RFC 8785 bytes for one validated record."""
    var optimizer = Optional[OptimizerConfiguration]()
    if configuration.has_optimizer_configuration():
        optimizer = configuration.optimizer_configuration()
    var workload = Optional[WorkloadConfiguration]()
    if configuration.has_workload_configuration():
        workload = configuration.workload_configuration()
    var execution = configuration.execution_configuration()
    var validated = _validate_configuration_records(
        configuration.contract_id(),
        configuration.model_configuration(),
        workload,
        optimizer,
        execution^,
    )
    var output = List[UInt8]()
    _append_text(output, '{"contract_id":"' + validated.contract_id() + '",')
    _append_execution(output, validated)
    _append_text(output, ",")
    _append_model(output, validated)
    _append_text(output, ",")
    _append_optimizer(output, validated)
    _append_text(output, ",")
    _append_workload(output, validated)
    _append_text(output, "}")
    return output^
