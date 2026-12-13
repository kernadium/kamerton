"""One runner-owned bridge from authenticated request JSON to closed typed configuration."""

from std.collections import List

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.configuration.admission import (
    parse_configuration,
    validate_configuration,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.types import EngineRequest


def _admit_configuration(
    request: EngineRequest,
) raises RunnerDispatchError -> ConfigurationRecord:
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(request.configuration())
    except _:
        raise RunnerDispatchError.invalid_request
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise RunnerDispatchError.invalid_request
    var configuration: ConfigurationRecord
    try:
        configuration = validate_configuration(
            parse_configuration(bytes, UInt64(len(bytes)), digest)
        )
    except _:
        raise RunnerDispatchError.invalid_request
    _require_matching_execution(request, configuration)
    return configuration^


def _require_matching_execution(
    request: EngineRequest, configuration: ConfigurationRecord
) raises RunnerDispatchError:
    var requested = request.requested_execution()
    var matches: Bool
    try:
        var configured = configuration.execution_configuration()
        matches = (
            requested.route() == configured.route()
            and requested.master_dtype()
            == configured.master_data_type().identifier()
            and requested.compute_dtype()
            == configured.compute_data_type().identifier()
            and requested.accumulation_dtype()
            == configured.accumulation_data_type().identifier()
            and requested.storage_dtype()
            == configured.storage_data_type().identifier()
            and requested.materialization_permission()
            == configured.materialization_permission()
        )
    except _:
        raise RunnerDispatchError.invalid_request
    if not matches:
        raise RunnerDispatchError.invalid_request
