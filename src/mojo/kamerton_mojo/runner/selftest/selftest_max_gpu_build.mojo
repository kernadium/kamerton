"""Private selected build-owned MAX selftest composition.

Explicit fixture packaging inputs, not caller request data or alternate aliases.
Collected numeric work stays NoEvidence and cannot become a public PASS.
"""

from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    capture_private_max_gpu_visibility_mapping,
    require_current_private_max_gpu_visibility,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
)
from kamerton_mojo.runner.selftest.selftest import (
    _InternalSelftestResult,
    _require_collected_results,
)
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
)
from kamerton_mojo.runner.selftest.selftest_common import (
    execute_build_owned_common_selftests,
)
from kamerton_mojo.runner.selftest.selftest_common_bindings import (
    bind_build_owned_common_output_identities,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    capture_build_owned_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    execute_max_gpu_graph_selftests,
)
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    execute_max_gpu_optimizer_selftests,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_roster import (
    PrivateMaxGpuBuildRoster,
    expand_private_max_gpu_build_roster,
)
from kamerton_mojo.runner.selftest.selftest_output_identity import (
    _SelftestOutputIdentityPair,
)
from kamerton_mojo.runner.selftest.selftest_numeric_bindings import (
    PrivateMaxGpuNumericOutputBindings,
    bind_private_max_numeric_output_identities,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
    RequestedExecution,
    RunnerJsonValue,
)


@fieldwise_init
struct PrivateMaxGpuBuildSelftestResult(Movable):
    """Retained independent content pairs and collected work, not report rows."""

    var collected: _InternalSelftestResult
    var common_output_pairs: List[_SelftestOutputIdentityPair]
    var numeric_output_bindings: PrivateMaxGpuNumericOutputBindings
    var build_roster: PrivateMaxGpuBuildRoster
    var selected_rows: List[RunnerJsonValue]


def execute_private_build_owned_max_gpu_selftest(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    repository_root: String,
    fixture_root: String,
    decisions: SnapshotConsumedVersions,
    build_routes: List[RequestedExecution],
) raises OperationFailure -> PrivateMaxGpuBuildSelftestResult:
    var route: DispatchRoute
    try:
        _ = _authenticate_request_identity(request)
        route = _admit_dispatch_semantics(request, inputs)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    if route != DispatchRoute.selftest:
        raise _usage("max_selftest_verb_required")
    var fixtures = capture_build_owned_selftest_fixtures(
        repository_root, fixture_root
    )
    authenticate_build_owned_selftest_generation(fixtures, decisions)
    var roster = expand_private_max_gpu_build_roster(fixtures, build_routes)
    var selected = roster.selected_rows(request.requested_execution())
    var mapping = capture_private_max_gpu_visibility_mapping(request)
    var mode = request.requested_execution().compute_dtype()
    var common = execute_build_owned_common_selftests(fixtures)
    var pairs = bind_build_owned_common_output_identities(fixtures, common)
    var graph = execute_max_gpu_graph_selftests(
        repository_root,
        fixtures,
        mode,
        mapping.selection.native_ordinal,
        mapping.selection.native_api,
    )
    var optimizer = execute_max_gpu_optimizer_selftests(
        repository_root,
        fixtures,
        mode,
        mapping.selection.native_ordinal,
        mapping.selection.native_api,
    )
    _require_collected_results(common, graph, optimizer, mode)
    var numeric_bindings = bind_private_max_numeric_output_identities(
        repository_root,
        fixtures,
        selected,
        request.requested_execution(),
        graph,
        optimizer,
    )
    require_current_private_max_gpu_visibility(mapping, request)
    return PrivateMaxGpuBuildSelftestResult(
        _InternalSelftestResult(
            fixtures.inventory_sha256(),
            mode,
            common^,
            graph^,
            optimizer^,
            "no_evidence",
        ),
        pairs^,
        numeric_bindings^,
        roster^,
        selected^,
    )
