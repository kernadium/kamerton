"""Current generated independent common answers/roster controls; no GPU execution.

Both build-owned selectors read the same generated current inventory and
authenticate its referenced data before executing independent common answers.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import (
    actual_consumed_versions,
    _digest,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.selftest.selftest_build_identity import (
    authenticate_build_owned_selftest_generation,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    PRIVATE_MAX_FIXTURE_ROOT,
)
from kamerton_mojo.runner.selftest.selftest_common import (
    execute_build_owned_common_selftests,
    execute_common_selftests,
)
from kamerton_mojo.runner.selftest.selftest_common_bindings import (
    bind_build_owned_common_output_identities,
)
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
    capture_build_owned_selftest_fixtures,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_roster import (
    PrivateMaxGpuBuildRoster,
    expand_private_max_gpu_build_roster,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_numeric_bindings import (
    _capture_numeric_output_pair,
    _selected_numeric_row,
    bind_private_max_numeric_output_identities,
)
from kamerton_mojo.runner.selftest.selftest_output_identity import (
    _SelftestOutputIdentityPair,
    project_selftest_output_identity,
)
from kamerton_mojo.runner.snapshot.snapshot_json import field, text
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RequestedExecution,
    RunnerJsonValue,
)
from tests.max_gpu.max_gpu_portable_state_tests import _request
from tests.runner.runner_graph_snapshot_tests import _canonical
from tests.runner.runner_snapshot_producer_identity_tests import _value


def _capture_selected() raises -> _AuthenticatedSelftestFixtures:
    try:
        return capture_build_owned_selftest_fixtures(
            native_cwd(),
            String(PRIVATE_MAX_FIXTURE_ROOT),
        )
    except error:
        raise Error("unexpected_selected_fixture_capture:" + error.message())


def _routes() raises -> List[RequestedExecution]:
    return [
        _request(False, "bf16").requested_execution(),
        _request(False, "fp32").requested_execution(),
    ]


def _common_pairs(
    fixtures: _AuthenticatedSelftestFixtures,
) raises -> List[_SelftestOutputIdentityPair]:
    try:
        authenticate_build_owned_selftest_generation(
            fixtures, actual_consumed_versions()
        )
        var results = execute_build_owned_common_selftests(fixtures)
        return bind_build_owned_common_output_identities(fixtures, results)
    except error:
        raise Error("unexpected_selected_common_binding:" + error.message())


def _member(row: RunnerJsonValue, name: String) raises -> String:
    try:
        return text(field(row, name))
    except error:
        raise Error("unexpected_selected_identity_member:" + error.message())


def _identity_member(
    pair: _SelftestOutputIdentityPair, expected: Bool, name: String
) raises -> String:
    try:
        return text(
            field(project_selftest_output_identity(pair, expected), name)
        )
    except _:
        raise Error("unexpected_selected_identity_projection")


def _roster(
    fixtures: _AuthenticatedSelftestFixtures, routes: List[RequestedExecution]
) raises -> PrivateMaxGpuBuildRoster:
    try:
        return expand_private_max_gpu_build_roster(fixtures, routes)
    except error:
        raise Error("unexpected_selected_roster_expansion:" + error.message())


def _selected(
    roster: PrivateMaxGpuBuildRoster, route: RequestedExecution
) raises -> List[RunnerJsonValue]:
    try:
        return roster.selected_rows(route)
    except error:
        raise Error("unexpected_selected_roster_selection:" + error.message())


def _control_digest(bytes: List[UInt8]) raises -> String:
    try:
        return _digest(bytes)
    except error:
        raise Error("unexpected_identity_control_digest:" + error.message())


def test_should_execute_independent_output_contracts_when_common_ids_are_selected() raises:
    # Given: Selected immutable common fixtures and independent expected contracts.
    var fixtures = _capture_selected()
    # When: Existing build-owned common paths compute their output pairs.
    var pairs = _common_pairs(fixtures)
    var names: List[String] = [
        "scalar_conversion",
        "initial_parameters",
        "normal_random_numbers",
        "random_permutation",
    ]
    var counts: List[String] = ["88", "427392", "16", "48"]
    # Then: Names, byte counts, hashes, contracts and expected bytes agree exactly.
    assert_equal(len(pairs), 4)
    for index in range(4):
        assert_equal(_identity_member(pairs[index], True, "name"), names[index])
        assert_equal(
            _identity_member(pairs[index], True, "byte_count"), counts[index]
        )
        assert_equal(pairs[index].expected_bytes, pairs[index].observed_bytes)
        assert_equal(
            _identity_member(pairs[index], True, "sha256"),
            _identity_member(pairs[index], False, "sha256"),
        )
        assert_equal(
            _identity_member(pairs[index], True, "contract_id"),
            "kamerton:tensorpack:1.0" if index
            == 1 else "kamerton:engine_protocol:1.0",
        )


def test_should_refuse_unknown_common_ids_when_shared_current_inventory_is_mutated() raises:
    # Given: Current captured fixtures with independently changed, unknown common IDs.
    var fixtures = _capture_selected()
    var source = (
        _canonical(fixtures.manifest)
        .replace("normal_random_numbers_kat", "unknown_common_case_a")
        .replace("random_permutation_kat", "unknown_common_case_b")
    )
    fixtures.manifest = _value(source)
    var refusals = List[String]()
    # When: Both common execution entries receive the same altered unit manifest.
    try:
        _ = execute_build_owned_common_selftests(fixtures)
    except error:
        refusals.append(error.message())
    try:
        _ = execute_common_selftests(fixtures)
    except error:
        refusals.append(error.message())
    # Then: Each refuses the unknown IDs, not an unrelated missing asset or generation.
    assert_equal(len(refusals), 2)
    for refusal in refusals:
        assert_equal(refusal, "selftest_common_row_identity_mismatch")


def test_should_select_six_rows_when_both_private_build_routes_expand() raises:
    # Given: Selected fixtures and the two declared private build routes.
    var fixtures = _capture_selected()
    var routes = _routes()
    # When: The build roster expands both routes and selects each invocation.
    var roster = _roster(fixtures, routes)
    # Then: Each selection has four common cases and one graph plus optimizer row.
    assert_equal(len(roster.rows), 8)
    assert_equal(len(roster.route_sha256s), 2)
    for route in routes:
        var selected = _selected(roster, route)
        assert_equal(len(selected), 6)
        var graph = 0
        var optimizer = 0
        for index in range(len(selected)):
            var purpose = _member(selected[index], "purpose")
            graph += Int(purpose == "graph_case1a_forward_backward")
            optimizer += Int(purpose == "optimizer_apply_kat")
        assert_equal(graph, 1)
        assert_equal(optimizer, 1)


def test_should_refuse_when_private_build_routes_are_empty_or_duplicated() raises:
    # Given: Selected immutable fixtures and empty or duplicated route lists.
    var fixtures = _capture_selected()
    var routes = _routes()
    var rejected = 0
    # When: The private build roster is expanded with each invalid route inventory.
    try:
        _ = expand_private_max_gpu_build_roster(
            fixtures, List[RequestedExecution]()
        )
    except _:
        rejected += 1
    try:
        _ = expand_private_max_gpu_build_roster(
            fixtures, [routes[0], routes[0]]
        )
    except _:
        rejected += 1
    # Then: Both invalid inventories refuse.
    assert_equal(rejected, 2)


def test_should_bind_numeric_fixture_ids_when_only_exact_selected_build_route_matches() raises:
    # Given: The selected roster for each of two private build routes.
    var fixtures = _capture_selected()
    var routes = _routes()
    var roster = _roster(fixtures, routes)
    # When: Numeric rows are selected under exact and mismatched route identities.
    for index in range(2):
        var selected = _selected(roster, routes[index])
        for purpose in ["graph_case1a_forward_backward", "optimizer_apply_kat"]:
            var row: RunnerJsonValue
            try:
                row = _selected_numeric_row(selected, routes[index], purpose)
            except error:
                raise Error("unexpected_numeric_row_binding:" + error.message())
            # Then: Exact purpose rows bind and the other route is refused.
            assert_equal(_member(row, "purpose"), purpose)
            var rejected = False
            try:
                _ = _selected_numeric_row(selected, routes[1 - index], purpose)
            except _:
                rejected = True
            assert_equal(rejected, True)


def _supplied_identity_control_result() raises -> _NumericSelftestResult:
    # Identity-port control only: these bytes are not GPU output or TensorPack
    # numerical execution. The actual collector validates TensorPack shape.
    var answer: List[UInt8] = [1, 2]
    var observed: List[UInt8] = [3, 4, 5]
    return _NumericSelftestResult(
        "graph_case1a_forward_backward",
        "fp32",
        "canonical_forward_v1",
        _control_digest(answer),
        _control_digest(observed),
        _control_digest(answer),
        UInt64(3),
        UInt64(1),
        "no_evidence",
        observed^,
    )


def _supplied_identity_control_answer() raises -> RunnerInputPayload:
    var bytes: List[UInt8] = [1, 2]
    return RunnerInputPayload(
        ArtifactReference(
            "phase01_expected_forward",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "",
            "2",
            _control_digest(bytes),
        ),
        bytes^,
    )


def test_should_keep_identities_independent_when_supplied_numeric_result_has_no_evidence() raises:
    # Given: Different supplied identity-port byte strings, not GPU numerical execution.
    var answer = _supplied_identity_control_answer()
    var result = _supplied_identity_control_result()
    var pair: _SelftestOutputIdentityPair
    # When: The numeric identity collector joins those supplied fixture identities.
    try:
        pair = _capture_numeric_output_pair(
            answer,
            result,
            "graph_case1a_forward_backward",
            "fp32",
            "canonical_forward_v1",
            UInt64(1),
            answer.reference().sha256(),
        )
    except error:
        raise Error("unexpected_numeric_identity_control:" + error.message())
    # Then: Expected and observed identities remain distinct with no numerical pass claim.
    assert_equal(pair.expected.name(), "phase01_expected_forward")
    assert_equal(pair.expected.byte_count(), "2")
    assert_equal(pair.observed.byte_count(), "3")
    assert_equal(pair.expected.sha256() == pair.observed.sha256(), False)
    assert_equal(result.disposition, "no_evidence")


def test_should_refuse_when_numeric_phase_count_tolerance_or_disposition_changes() raises:
    # Given: A no-evidence identity-port answer and four independently changed result fields.
    var answer = _supplied_identity_control_answer()
    var rejected = 0
    # When: The collector validates each supplied numeric identity result.
    for index in range(4):
        var result = _supplied_identity_control_result()
        if index == 0:
            result.phase = "canonical_backward_v1"
        elif index == 1:
            result.comparison_count = UInt64(2)
        elif index == 2:
            result.tolerance_sha256 = result.observed_sha256
        else:
            result.disposition = "pass"
        try:
            _ = _capture_numeric_output_pair(
                answer,
                result,
                "graph_case1a_forward_backward",
                "fp32",
                "canonical_forward_v1",
                UInt64(1),
                answer.reference().sha256(),
            )
        except _:
            rejected += 1
    # Then: Changed phase, count, tolerance or fabricated pass disposition all refuse.
    assert_equal(rejected, 4)


def test_should_refuse_when_selected_numeric_outputs_are_missing() raises:
    # Given: The exact selected fixture roster and empty graph/optimizer result lists.
    var fixtures = _capture_selected()
    var routes = _routes()
    var roster = _roster(fixtures, routes)
    var selected = _selected(roster, routes[0])
    var rejected = False
    # When: The build-owned collector attempts to bind selected numeric identities.
    try:
        _ = bind_private_max_numeric_output_identities(
            native_cwd(),
            fixtures,
            selected,
            routes[0],
            List[_NumericSelftestResult](),
            List[_NumericSelftestResult](),
        )
    except _:
        rejected = True
    # Then: Missing outputs refuse without constructing successful selected results.
    assert_equal(rejected, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
