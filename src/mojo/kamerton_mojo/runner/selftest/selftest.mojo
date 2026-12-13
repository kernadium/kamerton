"""Private six-purpose orchestration over existing product and fixture owners.

Four exact common rows plus graph and optimizer are the selected purposes, not
eight public rows merely because both numeric modes can be tested privately.
Public capability identity projection and MAX admission remain separate.
"""

from std.collections import List
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_consumed_versions,
)
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
)

from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_common import (
    _CommonSelftestResult,
    execute_common_selftests,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    capture_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    execute_graph_selftests,
    execute_max_gpu_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    execute_max_gpu_optimizer_selftests,
    execute_optimizer_selftests,
)


@fieldwise_init
struct _InternalSelftestResult(Movable):
    var fixture_inventory_sha256: String
    var numeric_mode: String
    var common: List[_CommonSelftestResult]
    var graph: List[_NumericSelftestResult]
    var optimizer: List[_NumericSelftestResult]
    var disposition: String


def _require_collected_results(
    common: List[_CommonSelftestResult],
    graph: List[_NumericSelftestResult],
    optimizer: List[_NumericSelftestResult],
    numeric_mode: String,
) raises OperationFailure:
    if len(common) != 4 or len(graph) != 2 or len(optimizer) != 16:
        raise _io("selftest_internal_roster_incomplete")
    for index in range(len(common)):
        var actual = _digest(common[index].observed_bytes)
        if (
            actual != common[index].observed_sha256
            or actual != common[index].expected_sha256
            or UInt64(len(common[index].observed_bytes))
            != common[index].byte_count
        ):
            raise _io("selftest_internal_exact_output_mismatch")
    for index in range(len(graph)):
        if (
            graph[index].numeric_mode != numeric_mode
            or graph[index].disposition != "no_evidence"
            or _digest(graph[index].observed_bytes)
            != graph[index].observed_sha256
        ):
            raise _io("selftest_internal_graph_result_mismatch")
    for index in range(len(optimizer)):
        if (
            optimizer[index].numeric_mode != numeric_mode
            or optimizer[index].disposition != "no_evidence"
            or _digest(optimizer[index].observed_bytes)
            != optimizer[index].observed_sha256
        ):
            raise _io("selftest_internal_optimizer_result_mismatch")


def _execute_internal_selftest_route(
    repository_root: String,
    numeric_mode: String,
    target: ExecutionTarget,
    mode_refusal: String,
) raises OperationFailure -> _InternalSelftestResult:
    if numeric_mode != "fp32" and numeric_mode != "bf16":
        raise _io(mode_refusal)
    var fixtures = capture_selftest_fixtures(repository_root)
    authenticate_build_owned_selftest_generation(
        fixtures, actual_consumed_versions()
    )
    var common = execute_common_selftests(fixtures)
    var graph: List[_NumericSelftestResult]
    var optimizer: List[_NumericSelftestResult]
    if target.is_cpu():
        graph = execute_graph_selftests(repository_root, fixtures, numeric_mode)
        optimizer = execute_optimizer_selftests(
            repository_root, fixtures, numeric_mode
        )
    else:
        var device = target.selected_device()
        if not device:
            raise _io("selftest_max_device_selection_missing")
        var selected = device.value()
        graph = execute_max_gpu_graph_selftests(
            repository_root,
            fixtures,
            numeric_mode,
            selected.native_ordinal,
            selected.native_api,
        )
        optimizer = execute_max_gpu_optimizer_selftests(
            repository_root,
            fixtures,
            numeric_mode,
            selected.native_ordinal,
            selected.native_api,
        )
    _require_collected_results(common, graph, optimizer, numeric_mode)
    # Neither successful exact rows nor nonempty numeric outputs bless TOL-001.
    return _InternalSelftestResult(
        fixtures.inventory_sha256(),
        numeric_mode,
        common^,
        graph^,
        optimizer^,
        "no_evidence",
    )


def execute_internal_selftest(
    repository_root: String, numeric_mode: String
) raises OperationFailure -> _InternalSelftestResult:
    return _execute_internal_selftest_route(
        repository_root,
        numeric_mode,
        ExecutionTarget.cpu(),
        "selftest_internal_mode_not_selected",
    )
