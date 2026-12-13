"""Exact formatter rows and typed configuration fixtures for codec KATs."""

from std.collections import List
from std.memory import bitcast
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ConfigurationError,
    ExecutionConfiguration,
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import (
    _format_configuration_number,
)
from tests.configuration.protected_formatter_rows import (
    _assert_formatted_number,
    _assert_nonfinite_number_refusal,
)


def _configuration_error_id(error: ConfigurationError) -> String:
    return error.identifier()


def _assert_format(
    row_id: String, binary64_bits: UInt64, expected: String
) raises:
    _assert_formatted_number[
        ConfigurationError,
        _format_configuration_number,
        _configuration_error_id,
    ](row_id, binary64_bits, expected)


def _assert_nonfinite_refusal(row_id: String, bits: UInt64) raises:
    _assert_nonfinite_number_refusal[
        ConfigurationError,
        _format_configuration_number,
        _configuration_error_id,
    ](row_id, bits, ConfigurationError.semantic)


def _midpoint_configuration() raises ConfigurationError -> ConfigurationRecord:
    var model = ModelConfiguration(
        1,
        1,
        1,
        1,
        1,
        False,
        bitcast[DType.float64](UInt64(0x42D75AFE235124E8)),
    )
    var optimizer = Optional[OptimizerConfiguration]()
    var fp32 = NumericDataType.from_identifier("fp32")
    var execution = ExecutionConfiguration(
        "mojo_cpu",
        "host",
        "mojo",
        "fp32",
        "x86_64",
        "cpu_0",
        fp32,
        fp32,
        fp32,
        fp32,
        "deny",
    )
    return ConfigurationRecord(
        "kamerton:configuration:1.0",
        model,
        WorkloadConfiguration(
            1, LossIdentity.from_identifier("mean_squared_error")
        ),
        optimizer,
        execution^,
    )


def _retained_training_configuration() raises ConfigurationError -> (
    ConfigurationRecord
):
    var model = ModelConfiguration(
        8,
        8,
        11,
        2,
        7,
        False,
        0.00000095367431640625,
    )
    var optimizer = Optional[OptimizerConfiguration](
        OptimizerConfiguration(
            OptimizerVariant.from_identifier("adamw32"),
            0.01,
            0.9,
            0.999,
            0.00000001,
            0.1,
        )
    )
    var fp32 = NumericDataType.from_identifier("fp32")
    var execution = ExecutionConfiguration(
        "none",
        "none",
        "none",
        "case1a_bf16",
        "none",
        "none",
        fp32,
        NumericDataType.from_identifier("bf16"),
        NumericDataType.from_identifier("fp64"),
        NumericDataType.from_identifier("bf16"),
        "none",
    )
    return ConfigurationRecord(
        "kamerton:configuration:1.0",
        model,
        WorkloadConfiguration(
            4, LossIdentity.from_identifier("softmax_cross_entropy")
        ),
        optimizer,
        execution^,
    )
