"""Shared execution configuration fixtures for Mojo tests."""

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    NumericDataType,
)


def _numeric_data_type(identifier: String) raises -> NumericDataType:
    try:
        return NumericDataType.from_identifier(identifier)
    except error:
        raise Error(
            "unexpected_numeric_data_type_refusal:" + error.identifier()
        )


def _execution(
    compute_identifier: String,
    accumulation_identifier: String = "fp32",
    storage_identifier: String = "",
    backend_id: String = "cpu_scalar",
    provider_id: String = "project_owned_scalar",
    configuration_id: String = "mojo_cpu_scalar_dtype_conversion_test",
    target_id: String = "cpu",
    device_id: String = "host_cpu",
) raises -> ExecutionConfiguration:
    var resolved_storage = (
        compute_identifier if storage_identifier == "" else storage_identifier
    )
    var master_data_type = _numeric_data_type("fp32")
    var compute_data_type = _numeric_data_type(compute_identifier)
    var accumulation_data_type = _numeric_data_type(accumulation_identifier)
    var storage_data_type = _numeric_data_type(resolved_storage)
    try:
        return ExecutionConfiguration(
            "mojo",
            backend_id,
            provider_id,
            configuration_id,
            target_id,
            device_id,
            master_data_type,
            compute_data_type,
            accumulation_data_type,
            storage_data_type,
            "forbid",
        )
    except _:
        raise Error("unexpected_execution_refusal")
