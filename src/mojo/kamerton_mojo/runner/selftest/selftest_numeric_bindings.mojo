"""Selected graph/optimizer output identities over retained independent packs.

These bindings preserve every phase/variant/apply output without qualifying
numerics. Actual collected results must still carry NoEvidence; no report or
public PASS can be obtained from a payload identity or structural match.
"""

from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.device.route_selection import (
    admit_private_max_gpu_execution_shape,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_fixtures import (
    _AuthenticatedSelftestFixtures,
)
from kamerton_mojo.runner.selftest.selftest_graph import (
    _fixture_payload,
)
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_roster import (
    _max_roster_route_bytes,
)
from kamerton_mojo.runner.selftest.selftest_output_identity import (
    _SelftestOutputIdentityPair,
    capture_selftest_output_identity_pair,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    digest,
    field,
    text,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RequestedExecution,
    RunnerJsonValue,
)


def _selected_numeric_row(
    selected_rows: List[RunnerJsonValue],
    route: RequestedExecution,
    purpose: String,
) raises OperationFailure -> RunnerJsonValue:
    admit_private_max_gpu_execution_shape(route)
    if len(selected_rows) != 6:
        raise _io("selftest_numeric_selected_row_inventory_incomplete")
    var route_bytes = _max_roster_route_bytes(route)
    var fixture_id = purpose + "__" + _digest(route_bytes)
    var found = -1
    for index in range(len(selected_rows)):
        if text(field(selected_rows[index], "purpose")) == purpose:
            if found != -1:
                raise _io("selftest_numeric_selected_row_duplicate")
            found = index
    if found == -1:
        raise _io("selftest_numeric_selected_row_missing")
    var row = selected_rows[found].copy()
    var comparison = field(row, "comparison")
    if (
        text(field(row, "fixture_id")) != fixture_id
        or text(field(comparison, "kind")) != "numerical"
        or canonical(field(comparison, "admitted_route")) != route_bytes
    ):
        raise _io("selftest_numeric_selected_row_identity_mismatch")
    return row^


def _require_declared_numeric_pack(
    declared: RunnerJsonValue, retained: ArtifactReference
) raises OperationFailure:
    if (
        text(field(declared, "byte_count")) != retained.byte_count()
        or text(field(declared, "contract_id")) != retained.contract_id()
        or text(field(declared, "media_type")) != retained.media_type()
        or digest(field(declared, "sha256")) != retained.sha256()
    ):
        raise _io("selftest_numeric_declared_answer_identity_mismatch")


def _require_tolerance_asset_identity(
    site: RunnerJsonValue, retained: ArtifactReference, refusal: String
) raises OperationFailure:
    var asset = field(site, "tolerance_asset_identity")
    if (
        digest(field(asset, "sha256")) != retained.sha256()
        or text(field(asset, "byte_count")) != retained.byte_count()
        or text(field(asset, "contract_id")) != retained.contract_id()
    ):
        raise _io(refusal)


def _capture_numeric_output_pair(
    answer: RunnerInputPayload,
    result: _NumericSelftestResult,
    purpose: String,
    mode: String,
    phase: String,
    count: UInt64,
    tolerance_sha: String,
) raises OperationFailure -> _SelftestOutputIdentityPair:
    var reference = answer.reference()
    if (
        result.fixture_id != purpose
        or result.numeric_mode != mode
        or result.phase != phase
        or result.disposition != "no_evidence"
        or result.expected_sha256 != reference.sha256()
        or result.observed_sha256 != _digest(result.observed_bytes)
        or result.observed_byte_count != UInt64(len(result.observed_bytes))
        or result.comparison_count != count
        or count == 0
        or result.tolerance_sha256 != tolerance_sha
        or reference.contract_id() != "kamerton:tensorpack:1.0"
        or reference.media_type() != "application/vnd.kamerton.tensorpack.v1"
    ):
        raise _io("selftest_numeric_collected_output_binding_mismatch")
    return capture_selftest_output_identity_pair(
        reference, answer.bytes(), result.observed_bytes
    )


def _graph_output_pairs(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    row: RunnerJsonValue,
    mode: String,
    results: List[_NumericSelftestResult],
) raises OperationFailure -> List[_SelftestOutputIdentityPair]:
    if len(results) != 2:
        raise _io("selftest_numeric_graph_output_inventory_incomplete")
    var input = _json_value(
        fixtures.content(digest(field(row, "input_sha256")))
    )
    var sources = array(field(input, "source_case_manifests"))
    if len(sources) != 1 or text(field(input, "numeric_mode")) != mode:
        raise _io("selftest_numeric_graph_source_inventory_mismatch")
    var manifest = _json_value(fixtures.referenced_content(sources[0]))
    var sites = array(field(field(row, "comparison"), "comparisons"))
    var phases: List[String] = ["canonical_forward_v1", "canonical_backward_v1"]
    var roles: List[String] = [
        "phase01_expected_forward",
        "phase01_expected_backward",
    ]
    var tolerances: List[String] = [
        "phase01_forward_tolerance",
        "phase01_backward_tolerance",
    ]
    var pairs = List[_SelftestOutputIdentityPair]()
    var total = UInt64(0)
    for index in range(2):
        var answer = _fixture_payload(repository_root, manifest, roles[index])
        var tolerance = _fixture_payload(
            repository_root, manifest, tolerances[index]
        )
        var count = UInt64(0)
        for site_index in range(len(sites)):
            ref site = sites[site_index]
            if text(field(site, "phase")) == phases[index]:
                _require_declared_numeric_pack(
                    field(site, "expected_pack_identity"), answer.reference()
                )
                _require_tolerance_asset_identity(
                    site,
                    tolerance.reference(),
                    "selftest_numeric_graph_tolerance_identity_mismatch",
                )
                count += 1
        total += count
        pairs.append(
            _capture_numeric_output_pair(
                answer,
                results[index],
                "graph_case1a_forward_backward",
                mode,
                phases[index],
                count,
                tolerance.reference().sha256(),
            )
        )
    if total != UInt64(len(sites)):
        raise _io("selftest_numeric_graph_phase_inventory_mismatch")
    return pairs^


def _optimizer_step_pairs(
    repository_root: String,
    manifest: RunnerJsonValue,
    step: RunnerJsonValue,
    variant: String,
    mode: String,
    ordinal: Int,
    results: List[_NumericSelftestResult],
    result_offset: Int,
) raises OperationFailure -> List[_SelftestOutputIdentityPair]:
    var prefix = "apply0" + String(ordinal + 1)
    if text(field(step, "apply_index")) != String(ordinal + 1):
        raise _io("selftest_numeric_optimizer_apply_order_mismatch")
    var expected = field(step, "expected_state")
    var groups = array(field(step, "groups"))
    var tolerance = _fixture_payload(
        repository_root, manifest, prefix + "_optimizer_tolerance"
    )
    var roles: List[String] = [
        prefix + "_next_parameters",
        prefix + "_next_optimizer_state_tensorpack",
    ]
    var fields: List[String] = ["parameters", "optimizer_state_tensorpack"]
    var phases: List[String] = ["master_parameters", "optimizer_state"]
    var pairs = List[_SelftestOutputIdentityPair]()
    for index in range(2):
        var answer = _fixture_payload(repository_root, manifest, roles[index])
        _require_declared_numeric_pack(
            field(expected, fields[index]), answer.reference()
        )
        var count = UInt64(0)
        for group_index in range(len(groups)):
            ref group = groups[group_index]
            var parameter_group = (
                text(field(group, "group")) == "master_parameters"
            )
            if parameter_group == (index == 0):
                var sites = array(field(group, "comparisons"))
                for site_index in range(len(sites)):
                    ref site = sites[site_index]
                    _require_declared_numeric_pack(
                        field(site, "expected_pack_identity"),
                        answer.reference(),
                    )
                    _require_tolerance_asset_identity(
                        site,
                        tolerance.reference(),
                        "selftest_numeric_optimizer_tolerance_identity_mismatch",
                    )
                    count += 1
        pairs.append(
            _capture_numeric_output_pair(
                answer,
                results[result_offset + index],
                "optimizer_apply_kat",
                mode,
                variant + "/" + prefix + "/" + phases[index],
                count,
                tolerance.reference().sha256(),
            )
        )
    return pairs^


def _optimizer_output_pairs(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    row: RunnerJsonValue,
    mode: String,
    results: List[_NumericSelftestResult],
) raises OperationFailure -> List[_SelftestOutputIdentityPair]:
    var variants = array(field(field(row, "comparison"), "variants"))
    var names: List[String] = ["adamw32", "hybrid_blockwise_adamw8bit"]
    if len(results) != 16 or len(variants) != 2:
        raise _io("selftest_numeric_optimizer_output_inventory_incomplete")
    var pairs = List[_SelftestOutputIdentityPair]()
    for index in range(2):
        if text(field(variants[index], "optimizer_variant")) != names[index]:
            raise _io("selftest_numeric_optimizer_variant_order_mismatch")
        var manifest = _json_value(
            fixtures.referenced_content(
                field(variants[index], "source_case_manifest")
            )
        )
        var steps = array(field(variants[index], "steps"))
        if len(steps) != 4 or text(field(manifest, "numeric_mode")) != mode:
            raise _io("selftest_numeric_optimizer_source_inventory_mismatch")
        for ordinal in range(4):
            var step_pairs = _optimizer_step_pairs(
                repository_root,
                manifest,
                steps[ordinal],
                names[index],
                mode,
                ordinal,
                results,
                index * 8 + ordinal * 2,
            )
            for pair_index in range(2):
                pairs.append(step_pairs[pair_index].copy())
    return pairs^


@fieldwise_init
struct PrivateMaxGpuNumericOutputBindings(Movable):
    var graph_fixture_id: String
    var optimizer_fixture_id: String
    var graph_pairs: List[_SelftestOutputIdentityPair]
    var optimizer_pairs: List[_SelftestOutputIdentityPair]


def bind_private_max_numeric_output_identities(
    repository_root: String,
    fixtures: _AuthenticatedSelftestFixtures,
    selected_rows: List[RunnerJsonValue],
    route: RequestedExecution,
    graph: List[_NumericSelftestResult],
    optimizer: List[_NumericSelftestResult],
) raises OperationFailure -> PrivateMaxGpuNumericOutputBindings:
    var graph_row = _selected_numeric_row(
        selected_rows, route, "graph_case1a_forward_backward"
    )
    var optimizer_row = _selected_numeric_row(
        selected_rows, route, "optimizer_apply_kat"
    )
    var graph_pairs = _graph_output_pairs(
        repository_root, fixtures, graph_row, route.compute_dtype(), graph
    )
    var optimizer_pairs = _optimizer_output_pairs(
        repository_root,
        fixtures,
        optimizer_row,
        route.compute_dtype(),
        optimizer,
    )
    return PrivateMaxGpuNumericOutputBindings(
        text(field(graph_row, "fixture_id")),
        text(field(optimizer_row, "fixture_id")),
        graph_pairs^,
        optimizer_pairs^,
    )
