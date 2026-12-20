"""Shared typed MAX GPU execution and request fixture conversion for Mojo tests."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.device.route_selection import (
    admit_private_max_gpu_execution_shape,
)
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.runner.runner_dispatch_test_support import _parse


def _gpu_execution(
    dtype: String,
    backend_id: String = "gpu_max",
    provider_id: String = "project_owned_max",
    device_id: String = "hip_gpu0",
) raises -> ExecutionConfiguration:
    return _execution(
        dtype,
        backend_id=backend_id,
        provider_id=provider_id,
        configuration_id="mojo_gpu_max_" + dtype,
        target_id="gpu",
        device_id=device_id,
    )


def _as_gpu_request(
    var request: EngineRequest,
    dtype: String,
    prefix_outputs: Bool = False,
    request_id: String = "",
) raises -> EngineRequest:
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except error:
        raise Error("gpu_fixture_configuration_refused:" + error.identifier())
    configuration._execution = _gpu_execution(dtype)
    var config_bytes: List[UInt8]
    try:
        config_bytes = serialize_configuration(configuration)
    except _:
        raise Error("gpu_fixture_config_encoding_refused")
    try:
        var parser = _JsonParser(config_bytes)
        request._configuration = RunnerJsonValue(parser.parse())
    except _:
        raise Error("gpu_fixture_config_parse_refused")
    request._requested_execution._route._backend_id = "gpu_max"
    request._requested_execution._route._provider_id = "project_owned_max"
    request._requested_execution._route._configuration_id = (
        "mojo_gpu_max_" + dtype
    )
    request._requested_execution._route._target_id = "gpu"
    request._requested_execution._route._device_id = "hip_gpu0"
    if request_id != "":
        request._request_id = request_id
    if prefix_outputs:
        for index in range(len(request._expected_outputs)):
            if not request._expected_outputs[index]._path.startswith(
                "outputs/"
            ):
                request._expected_outputs[index]._path = (
                    "outputs/" + request._expected_outputs[index]._path
                )
    var canonical_request: List[UInt8]
    try:
        canonical_request = _canonical_request_bytes(request)
    except _:
        raise Error("gpu_fixture_request_encoding_refused")
    var reparsed = _parse(String(from_utf8=canonical_request))
    try:
        admit_private_max_gpu_execution_shape(reparsed.requested_execution())
    except error:
        raise Error("gpu_fixture_route_refused:" + error.message())
    return reparsed^
