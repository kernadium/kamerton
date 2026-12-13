"""Current inline snapshot composition from real native payloads and explicit codec-only build facts."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.runner.graph.model_graph_execution import (
    encode_model_backward_packs,
)
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.graph.graph_snapshot import (
    encode_graph_snapshot,
    graph_snapshot_provenance,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.graph.graph_snapshot_admission import (
    _snapshot_shape,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import ResourceBudget
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_backward_support import (
    _cpu_backward,
    _scalar_engine,
)
from tests.graph.graph_forward_support import _cpu_engine, _workload
from tests.ordinary.ordinary_backward_tests import _backward_request, _prepared
from tests.ordinary.ordinary_forward_tests import _inputs, _request
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _field(value: RunnerJsonValue, expected: String) raises -> RunnerJsonValue:
    try:
        var cursor = _TokenCursor(value.tokens())
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            var child = cursor.take_json_value()
            if name == expected:
                return child^
    except _:
        raise Error("invalid_snapshot_projection_fixture")
    raise Error("snapshot_field_absent:" + expected)


def _canonical(value: RunnerJsonValue) raises -> String:
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(value)
    except _:
        raise Error("invalid_snapshot_canonical_fixture")
    return String(from_utf8=bytes)


def _reference(role: String, bytes: List[UInt8]) raises -> ArtifactReference:
    return ArtifactReference(
        role,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
        role + ".stpk",
        String(len(bytes)),
        _hash(bytes),
    )


def _decisions() -> SnapshotConsumedVersions:
    # Explicit shape-only fixtures, never an active-decision or source/build gate claim.
    return SnapshotConsumedVersions(
        '{"graph":"unit_graph_v1"}',
        '{"tensorpack":"kamerton:tensorpack:1.0"}',
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )


def _assert_missing_version_map_refused(snapshot: RunnerJsonValue) raises:
    # The closed snapshot shape requires spec_versions and refuses unknown fields.
    var source = _canonical(snapshot)
    var mutated = _value(
        source.replace('"spec_versions":', '"unknown_field_a":')
    )
    var refusal = String("")
    try:
        _snapshot_shape(mutated)
    except error:
        refusal = error.message()
    assert_equal(refusal, "missing_snapshot_json_field:spec_versions")


def _assert_forward_cache_snapshot_fields(
    snapshot: RunnerJsonValue,
    engine: InitializedEngine,
    bytes: List[UInt8],
    artifact: ArtifactReference,
) raises:
    assert_equal(
        _canonical(_field(snapshot, "snapshot_identity")),
        '{"payload_artifact_name":"activation_cache","phase":"forward","producer_verb":"forward","type":"activation_cache_v1"}',
    )
    _assert_missing_version_map_refused(snapshot)
    assert_equal(
        _canonical(_field(snapshot, "parameter_generation_id")),
        '"' + engine.parameter_generation_id() + '"',
    )
    assert_equal(
        _canonical(_field(snapshot, "parameter_fingerprint_sha256")),
        '"' + engine.parameter_fingerprint_sha256() + '"',
    )
    assert_equal(
        _canonical(_field(snapshot, "target_artifact_identity")), "null"
    )
    assert_equal(
        _canonical(_field(snapshot, "optimizer_state_identity")), "null"
    )
    assert_equal(_canonical(_field(snapshot, "prng_identity")), "null")
    assert_equal(_canonical(_field(snapshot, "producer_identity")), _fixture())
    assert_equal(
        _canonical(
            _field(_field(snapshot, "payload_inventory_identity"), "artifact")
        ),
        '{"byte_count":"'
        + String(len(bytes))
        + '","contract_id":"kamerton:tensorpack:1.0","media_type":"application/vnd.kamerton.tensorpack.v1","name":"activation_cache","sha256":"'
        + artifact.sha256()
        + '"}',
    )


def test_should_bind_real_cache_with_null_optimizer_prng_and_target_when_forward_snapshot_is_built() raises:
    # Given: Real native retained forward bytes and an explicitly labelled codec-only producer object.
    var inputs = _inputs(True)
    var request = _request(True, "fp32", inputs)
    request._expected_outputs.append(
        OutputDeclaration(
            "activation_cache",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "activation_cache.stpk",
        )
    )
    var request_bytes: List[UInt8]
    try:
        request_bytes = _canonical_request_bytes(request)
    except _:
        raise Error("invalid_cache_snapshot_request_fixture")
    request = _parse(String(from_utf8=request_bytes))
    var engine = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](engine, _workload())
    var execution = _execution("fp32")
    var bytes: List[UInt8]
    try:
        _ = runtime.execute_forward(
            [Float32(2.0)],
            request.request_id(),
            ModelLossInput.mse([Float32(0.0)]),
        )
        bytes = runtime.export_activation_cache(execution)
    except _:
        raise Error("unexpected_native_cache_dump_refusal")
    var artifact = _reference("activation_cache", bytes)
    var value = _value(_fixture())
    # When: The graph snapshot is encoded from the retained forward cache.
    var snapshot: RunnerJsonValue
    try:
        var producer = admit_mojo_snapshot_producer(value)
        snapshot = encode_graph_snapshot(
            request,
            engine,
            True,
            inputs[1].reference(),
            Optional[ArtifactReference](),
            artifact,
            bytes,
            ResourceBudget(UInt64(len(bytes)), 64, UInt64(len(bytes))),
            producer,
            _decisions(),
        )
    except error:
        raise Error("unexpected_cache_snapshot_refusal:" + error.message())
    # Then: The current inline fifteen-field identity and null facts are exact.
    _assert_forward_cache_snapshot_fields(snapshot, engine, bytes, artifact)


def test_should_bind_complete_gradients_and_target_when_backward_phase_snapshot_is_built() raises:
    # Given: A complete real native reverse result and exact ordinary source references.
    var inputs = _inputs(True)
    var request = _backward_request("bf16", inputs)
    var engine = _scalar_engine()
    var runtime = _cpu_engine[DType.bfloat16](engine, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)],
        request.request_id(),
        ModelLossInput.mse([Float32(0.0)]),
    )
    var reverse = _cpu_backward(runtime, request.request_id())
    var bytes: List[UInt8]
    try:
        bytes = encode_model_backward_packs(
            reverse, [UInt64(1), UInt64(1)]
        ).gradient_bytes.copy()
    except _:
        raise Error("unexpected_gradient_snapshot_encoding_refusal")
    var artifact = _reference("gradient_snapshot", bytes)
    var value = _value(_fixture())
    var snapshot: RunnerJsonValue
    try:
        var producer = admit_mojo_snapshot_producer(value)
        snapshot = encode_graph_snapshot(
            request,
            engine,
            False,
            inputs[1].reference(),
            Optional[ArtifactReference](inputs[2].reference()),
            artifact,
            bytes,
            ResourceBudget(UInt64(len(bytes)), 8, UInt64(len(bytes))),
            producer,
            _decisions(),
        )
    except error:
        raise Error("unexpected_gradient_snapshot_refusal:" + error.message())
    # When: One graph-only provenance object is composed from that exact snapshot.
    var provenance: RunnerJsonValue
    try:
        provenance = graph_snapshot_provenance(snapshot)
    except _:
        raise Error("unexpected_graph_provenance_refusal")
    # Then: Gradient identity is the backward phase, with actual target and no update/training claims.
    assert_equal(
        _canonical(_field(snapshot, "snapshot_identity")),
        '{"payload_artifact_name":"gradient_snapshot","phase":"backward","producer_verb":"backward","type":"gradient_snapshot_v1"}',
    )
    assert_equal(
        _canonical(
            _field(_field(snapshot, "target_artifact_identity"), "sha256")
        ),
        '"' + inputs[2].reference().sha256() + '"',
    )
    assert_equal(_canonical(_field(provenance, "update_evidence")), "null")
    assert_equal(_canonical(_field(provenance, "train_steps")), "[]")
    assert_equal(
        _canonical(_field(provenance, "source_state_configuration_sha256")),
        "null",
    )
    var outputs = _prepared(request, inputs)
    var request_sha = _hash(request._source_snapshot())
    var report_bytes: List[UInt8]
    var reported_provenance: RunnerJsonValue
    try:
        report_bytes = encode_success_report(
            request,
            request_sha,
            outputs,
            Optional[RunnerJsonValue](provenance.copy()),
        )
        var report = _parse_canonical_report(report_bytes)
        reported_provenance = report.provenance.copy()
    except _:
        raise Error("unexpected_explicit_graph_report_refusal")
    assert_equal(_canonical(reported_provenance), _canonical(provenance))


def test_should_refuse_when_success_report_requires_snapshot_but_provenance_is_empty() raises:
    # Given: Ordinary backward output declarations without their mandatory snapshot provenance.
    var inputs = _inputs(True)
    var request = _backward_request("fp32", inputs)
    var digest = _hash(request._source_bytes)
    var outputs = _prepared(request, inputs)
    var refused = False
    # When: The generic success producer is called without an operation-owned inline snapshot.
    try:
        _ = encode_success_report(request, digest, outputs)
    except _:
        refused = True
    # Then: It cannot publish a successful snapshot-producing report with empty or default facts.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
