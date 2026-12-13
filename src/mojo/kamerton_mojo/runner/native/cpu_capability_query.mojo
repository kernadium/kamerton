"""Actual CPU source facts and current-process custody; no hardware qualification."""

from std.ffi import external_call
from kamerton_mojo.engine import CapabilitySnapshot, query_capabilities
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_snapshot_context import (
    _digest,
    _executed_application_sha256,
    actual_consumed_versions,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_identity import _append_execution
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    capture_build_owned_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_roster import (
    _expanded_max_roster_row,
    _sort_max_roster_rows,
    _encode_max_roster_rows,
    _require_max_roster_common_rows,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    field,
    text,
)
from kamerton_mojo.runner.types import RequestedExecution, RunnerJsonValue


def cpu_json(source: String) raises OperationFailure -> RunnerJsonValue:
    var bytes = List[UInt8]()
    _append_ascii(bytes, source)
    return _json_value(bytes)


def cpu_text(value: RunnerJsonValue) raises OperationFailure -> String:
    var bytes = canonical(value)
    try:
        return String(from_utf8=bytes)
    except _:
        raise _io("cpu_capability_json_encoding_failed")


def cpu_quote(value: String) raises OperationFailure -> String:
    var bytes = List[UInt8]()
    _append_json_string(bytes, value)
    try:
        return String(from_utf8=bytes)
    except _:
        raise _io("cpu_capability_text_encoding_failed")


def cpu_execution(route: RequestedExecution) raises OperationFailure -> String:
    var bytes = List[UInt8]()
    _append_execution(bytes, route)
    return cpu_text(_json_value(bytes))


def _current_cpu_host() raises OperationFailure -> String:
    # Resource bound for one POSIX hostname, never a model or work-count bound.
    var bytes = List[UInt8]()
    bytes.resize(4096, UInt8(0))
    var length = external_call["kamerton_mojo_cpu_hostname_copy", Int64](
        bytes.unsafe_ptr(), UInt64(len(bytes))
    )
    if length <= 0 or length >= Int64(len(bytes)):
        raise _io("cpu_current_host_query_incomplete")
    bytes.resize(Int(length), UInt8(0))
    try:
        return String(from_utf8=bytes)
    except _:
        raise _io("cpu_current_host_query_not_utf8")


def _cpu_roster_sha256(
    repository_root: String, route: RequestedExecution
) raises OperationFailure -> String:
    var fixtures = capture_build_owned_selftest_fixtures(
        repository_root, "tests/conformance/selftest-fixtures"
    )
    authenticate_build_owned_selftest_generation(
        fixtures, actual_consumed_versions()
    )
    var rows = fixtures.common_rows()
    _require_max_roster_common_rows(rows)
    var route_bytes = canonical(cpu_json(cpu_execution(route)))
    var route_sha = _digest(route_bytes)
    var templates = fixtures.route_templates()
    var count = 0
    for index in range(len(templates)):
        closed(templates[index], [String("numeric_mode"), "row"])
        if (
            text(field(templates[index], "numeric_mode"))
            == route.compute_dtype()
        ):
            # Existing protected expansion law is backend-neutral; only the
            # MAX route admission wrapper is intentionally not reused here.
            rows.append(
                _expanded_max_roster_row(
                    field(templates[index], "row"), route_bytes, route_sha
                )
            )
            count += 1
    if count != 2:
        raise _io("cpu_selftest_roster_template_pair_missing")
    _sort_max_roster_rows(rows)
    return _digest(_encode_max_roster_rows(rows))


@fieldwise_init
struct CpuCapabilityQuery(Movable):
    var route: RequestedExecution
    var snapshot: CapabilitySnapshot
    var device_key: RunnerJsonValue
    var producer_sha256: String
    var producer_argv: List[String]
    var roster_sha256: String


def capture_cpu_capability_query(
    route: RequestedExecution,
    arguments: List[String],
    repository_root: String,
) raises OperationFailure -> CpuCapabilityQuery:
    var snapshot: CapabilitySnapshot
    try:
        snapshot = query_capabilities()
    except _:
        raise _io("cpu_capability_source_query_failed")
    var host = _current_cpu_host()
    var key = cpu_json(
        '{"backend_id":"cpu_scalar","device_id":"host_cpu","engine_id":"mojo",'
        + '"provider_id":"project_owned_scalar","target_identity":{"scheme":"posix_hostname","value":'
        + cpu_quote(host)
        + "}}"
    )
    return CpuCapabilityQuery(
        route,
        snapshot^,
        key^,
        _executed_application_sha256(),
        arguments.copy(),
        _cpu_roster_sha256(repository_root, route),
    )


def cpu_source_type_present(
    query: CpuCapabilityQuery, dtype: String
) raises OperationFailure -> Bool:
    var rows = query.snapshot.data_type_capabilities()
    var count = 0
    var present = False
    for index in range(len(rows)):
        if rows[index].data_type().identifier() == dtype:
            count += 1
            present = rows[index].type_present()
    if count != 1:
        raise _io("cpu_capability_source_dtype_denominator_changed")
    return present


def cpu_residency(
    query: CpuCapabilityQuery, forward: Bool
) raises OperationFailure -> String:
    var implemented = (
        query.snapshot.cpu_resident_forward_sequence_implemented() if forward else query.snapshot.cpu_training_state_residency_implemented()
    )
    return (
        '[{"resolved_execution":'
        + cpu_execution(query.route)
        + ',"status":'
        + cpu_quote("implemented" if implemented else "not_started")
        + "}]"
    )


def cpu_repeatability(
    query: CpuCapabilityQuery,
) raises OperationFailure -> String:
    return (
        '[{"declaration":"repeatable","resolved_execution":'
        + cpu_execution(query.route)
        + ',"status":"not_assessed"}]'
    )
