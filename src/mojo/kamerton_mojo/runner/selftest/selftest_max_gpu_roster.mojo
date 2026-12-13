"""Private per-build MAX roster instantiation from authenticated shared templates.

Uses the existing protected expansion law, never generates independent answers.
Prospective build routes are not runtime mapping/capability admission or PASS.
"""

from kamerton_mojo.configuration.canonical_json import _insertion_sort
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.device.route_selection import (
    admit_private_max_gpu_execution_shape,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.request.request_identity import _append_execution
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    canonical,
    closed,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import RequestedExecution, RunnerJsonValue


def _max_roster_route_bytes(
    route: RequestedExecution,
) raises OperationFailure -> List[UInt8]:
    admit_private_max_gpu_execution_shape(route)
    var bytes = List[UInt8]()
    _append_execution(bytes, route)
    return bytes^


def _expanded_max_roster_row(
    row: RunnerJsonValue,
    route_bytes: List[UInt8],
    route_sha256: String,
) raises OperationFailure -> RunnerJsonValue:
    closed(
        row,
        ["fixture_id", "purpose", "contract_id", "input_sha256", "comparison"],
    )
    var purpose = text(field(row, "purpose"))
    if (
        purpose != "graph_case1a_forward_backward"
        and purpose != "optimizer_apply_kat"
        or text(field(row, "fixture_id")) != purpose
        or text(field(row, "contract_id")) != "kamerton:engine_protocol:1.0"
    ):
        raise _io("selftest_max_roster_template_identity_invalid")
    var comparison = field(row, "comparison")
    closed(
        comparison,
        [
            "kind",
            "comparisons" if purpose
            == "graph_case1a_forward_backward" else "variants",
        ],
    )
    if text(field(comparison, "kind")) != "numerical":
        raise _io("selftest_max_roster_template_comparison_invalid")
    var original = canonical(comparison)
    var bytes = List[UInt8]()
    _append_ascii(bytes, '{"comparison":{"admitted_route":')
    for byte in route_bytes:
        bytes.append(byte)
    _append_ascii(bytes, ",")
    # Original canonical comparison starts with {; its closing } remains.
    for index in range(1, len(original)):
        bytes.append(original[index])
    _append_ascii(
        bytes, ',"contract_id":"kamerton:engine_protocol:1.0","fixture_id":'
    )
    _append_json_string(bytes, purpose + "__" + route_sha256)
    _append_ascii(bytes, ',"input_sha256":')
    _append_json_string(bytes, digest(field(row, "input_sha256")))
    _append_ascii(bytes, ',"purpose":')
    _append_json_string(bytes, purpose)
    _append_ascii(bytes, "}")
    return _json_value(bytes)


@fieldwise_init
struct _NamedRosterRow(Movable):
    var fixture_id: String
    var row: RunnerJsonValue


def _roster_row_precedes(left: _NamedRosterRow, right: _NamedRosterRow) -> Bool:
    return left.fixture_id < right.fixture_id


def _sort_max_roster_rows(
    mut rows: List[RunnerJsonValue],
) raises OperationFailure:
    # All selected fixture IDs are ASCII; ordinal order equals UTF-8 order.
    var named = List[_NamedRosterRow]()
    for index in range(len(rows)):
        named.append(
            _NamedRosterRow(
                text(field(rows[index], "fixture_id")), rows[index].copy()
            )
        )
    _insertion_sort[_NamedRosterRow, _roster_row_precedes](named)
    for index in range(1, len(named)):
        if named[index - 1].fixture_id == named[index].fixture_id:
            raise _io("selftest_max_roster_duplicate_fixture")
    rows.clear()
    for index in range(len(named)):
        rows.append(named[index].row.copy())


def _encode_max_roster_rows(
    rows: List[RunnerJsonValue],
) raises OperationFailure -> List[UInt8]:
    var bytes = List[UInt8]()
    _append_ascii(bytes, "[")
    for index in range(len(rows)):
        if index != 0:
            _append_ascii(bytes, ",")
        for byte in canonical(rows[index]):
            bytes.append(byte)
    _append_ascii(bytes, "]")
    return bytes^


@fieldwise_init
struct PrivateMaxGpuBuildRoster(Movable):
    var bytes: List[UInt8]
    var sha256: String
    var rows: List[RunnerJsonValue]
    var route_sha256s: List[String]

    def selected_rows(
        self, route: RequestedExecution
    ) raises OperationFailure -> List[RunnerJsonValue]:
        if (
            _digest(self.bytes) != self.sha256
            or _encode_max_roster_rows(self.rows) != self.bytes
            or len(self.rows) != 4 + 2 * len(self.route_sha256s)
        ):
            raise _io("selftest_max_roster_retained_bytes_changed")
        var route_sha = _digest(_max_roster_route_bytes(route))
        var found = False
        for sha in self.route_sha256s:
            found = found or sha == route_sha
        if not found:
            raise _io("selftest_max_roster_selected_route_missing")
        var selected = List[RunnerJsonValue]()
        for index in range(len(self.rows)):
            var name = text(field(self.rows[index], "fixture_id"))
            if (
                name == "dtype_scalar_conversion_kat"
                or name == "initialization_kat"
                or name == "normal_random_numbers_kat"
                or name == "random_permutation_kat"
                or name == "graph_case1a_forward_backward__" + route_sha
                or name == "optimizer_apply_kat__" + route_sha
            ):
                selected.append(self.rows[index].copy())
        if len(selected) != 6:
            raise _io("selftest_max_roster_selected_rows_incomplete")
        return selected^


def _require_max_roster_common_rows(
    rows: List[RunnerJsonValue],
) raises OperationFailure:
    var names: List[String] = [
        "dtype_scalar_conversion_kat",
        "initialization_kat",
        "normal_random_numbers_kat",
        "random_permutation_kat",
    ]
    if len(rows) != 4:
        raise _io("selftest_max_roster_common_rows_incomplete")
    for index in range(4):
        if text(field(rows[index], "fixture_id")) != names[index]:
            raise _io("selftest_max_roster_common_identity_mismatch")


def expand_private_max_gpu_build_roster(
    fixtures: _AuthenticatedSelftestFixtures,
    routes: List[RequestedExecution],
) raises OperationFailure -> PrivateMaxGpuBuildRoster:
    if len(routes) == 0:
        raise _io("selftest_max_roster_build_routes_empty")
    var rows = fixtures.common_rows()
    _require_max_roster_common_rows(rows)
    var templates = fixtures.route_templates()
    var route_shas = List[String]()
    for route_index in range(len(routes)):
        var route_bytes = _max_roster_route_bytes(routes[route_index])
        var route_sha = _digest(route_bytes)
        for previous in route_shas:
            if previous == route_sha:
                raise _io("selftest_max_roster_duplicate_build_route")
        route_shas.append(route_sha)
        var count = 0
        for template_index in range(len(templates)):
            ref template = templates[template_index]
            closed(template, ["numeric_mode", "row"])
            if (
                text(field(template, "numeric_mode"))
                == routes[route_index].compute_dtype()
            ):
                rows.append(
                    _expanded_max_roster_row(
                        field(template, "row"), route_bytes, route_sha
                    )
                )
                count += 1
        if count != 2:
            raise _io("selftest_max_roster_route_template_pair_missing")
    _sort_max_roster_rows(rows)
    var bytes = _encode_max_roster_rows(rows)
    var sha = _digest(bytes)
    return PrivateMaxGpuBuildRoster(bytes^, sha, rows^, route_shas^)
