"""BDD tests for engine-owned Mojo CPU capability decisions."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import ExecutionRoute
from kamerton_mojo.engine import query_capabilities, CapabilitySnapshot
from kamerton_mojo.runner.native.cpu_capability_query import (
    CpuCapabilityQuery,
    cpu_json,
    cpu_text,
)
from kamerton_mojo.runner.native.cpu_capability_encoding import (
    encode_cpu_capability_evidence,
    encode_cpu_capabilities,
)
from kamerton_mojo.runner.native.cpu_capability_publication import (
    CpuCapabilityAuthority,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import array, canonical, field
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RequestedExecution,
    RunnerJsonValue,
)


def _query() raises -> CapabilitySnapshot:
    try:
        return query_capabilities()
    except _:
        raise Error("unexpected_capability_query_refusal")


def test_should_report_only_proved_facts_when_capabilities_are_queried() raises:
    # Given: The Mojo CPU scalar mechanism and its frozen witness battery.
    # When: The engine evaluates its own native capability surface.
    var snapshot = _query()
    var rows = snapshot.data_type_capabilities()
    # Then: The fixed dtype denominator is complete without acceleration claims.
    assert_equal(snapshot.strict_scalar_semantics_supported(), True)
    assert_equal(
        snapshot.strict_scalar_provider_identity(),
        (
            "core_math_logf_269440ffe229e3f825cb029f1ba89c8cdd7244da_"
            "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067_"
            "mojo_core_math_logf_port_v1_strict_scalar_semantics_battery_v1"
        ),
    )
    var expected_data_types: List[String] = ["bf16", "fp16", "fp32"]
    assert_equal(len(rows), len(expected_data_types))
    for index in range(len(rows)):
        assert_equal(
            rows[index].data_type().identifier(), expected_data_types[index]
        )
        assert_equal(rows[index].type_present(), True)
        assert_equal(rows[index].library_accelerated(), False)
        assert_equal(rows[index].native_matrix_core_on_this_device(), False)
    assert_equal(snapshot.runtime_topology_exposed(), False)
    assert_equal(snapshot.vector_instruction_route_present(), False)
    assert_equal(snapshot.software_managed_shared_memory_route_present(), False)
    assert_equal(snapshot.cpu_training_state_residency_implemented(), True)
    assert_equal(snapshot.cpu_resident_forward_sequence_implemented(), True)


def test_should_preserve_snapshot_when_returned_row_collection_is_mutated() raises:
    # Given: One immutable capability snapshot and a caller-owned row copy.
    var snapshot = _query()
    var caller_rows = snapshot.data_type_capabilities()
    # When: The caller changes only its returned collection.
    caller_rows.append(caller_rows[0])
    # Then: A later projection retains the exact three-row denominator.
    assert_equal(len(caller_rows), 4)
    assert_equal(len(snapshot.data_type_capabilities()), 3)


def _cpu_fixture_route(
    provider: String = "project_owned_scalar",
) -> RequestedExecution:
    return RequestedExecution(
        ExecutionRoute(
            "mojo",
            "cpu_scalar",
            provider,
            "mojo_cpu_scalar_bf16",
            "cpu",
            "host_cpu",
        ),
        "fp32",
        "bf16",
        "fp32",
        "bf16",
        "forbid",
    )


def _cpu_query_fixture() raises -> CpuCapabilityQuery:
    var snapshot = _query()
    try:
        var key = cpu_json(
            '{"backend_id":"cpu_scalar","device_id":"host_cpu","engine_id":"mojo",'
            + '"provider_id":"project_owned_scalar","target_identity":{"scheme":"posix_hostname","value":"SYNTHETIC-host"}}'
        )
        return CpuCapabilityQuery(
            _cpu_fixture_route(),
            snapshot^,
            key^,
            String("a") * 64,
            [String("SYNTHETIC-CPU-fixture"), "capabilities"],
            String("b") * 64,
        )
    except error:
        raise Error("cpu_capability_schema_fixture_failed:" + error.message())


def test_should_bind_cpu_snapshot_when_capability_evidence_is_projected() raises:
    # Given: Synthetic process/roster identities and the existing CPU snapshot owner.
    var query = _cpu_query_fixture()
    var bytes: List[UInt8]
    var artifact: ArtifactReference
    var valid: Bool
    var result: RunnerJsonValue
    # When: The CPU capability evidence and result are encoded and authenticated.
    try:
        bytes = encode_cpu_capability_evidence(query)
        artifact = ArtifactReference(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "fixture-capability.json",
            String(len(bytes)),
            _digest(bytes),
        )
        result = _json_value(encode_cpu_capabilities(query, artifact, bytes))
        var evidence = _json_value(bytes)
        var predicates = array(field(result, "predicate_rows"))
        var devices = array(field(result, "device_rows"))
        var repeat = array(field(result, "repeatability"))
        valid = len(devices) == 1 and len(predicates) == 7
        valid = (
            valid
            and cpu_text(field(predicates[0], "predicate_value"))
            == '"not_claimed"'
        )
        valid = (
            valid
            and cpu_text(field(predicates[2], "predicate_value")) == "true"
        )
        valid = (
            valid
            and cpu_text(field(predicates[0], "evidence_reference")) == "null"
        )
        valid = (
            valid and cpu_text(field(repeat[0], "status")) == '"not_assessed"'
        )
        valid = valid and canonical(
            field(result, "resident_forward_sequence")
        ) == canonical(field(evidence, "resident_forward_sequence"))
    except error:
        raise Error(
            "cpu_capability_schema_projection_failed:" + error.message()
        )
    var authority = CpuCapabilityAuthority(query^, artifact, bytes^)
    var foreign_refused = False
    try:
        authority.authenticate_capabilities(
            _cpu_fixture_route(), artifact, result
        )
        try:
            authority.authenticate_capabilities(
                _cpu_fixture_route("foreign_provider"), artifact, result
            )
        except _:
            foreign_refused = True
    except _:
        raise Error("cpu_capability_fixture_authority_refused")
    # Then: The source query is authenticated without acceleration or a selftest PASS.
    assert_equal(valid, True)
    assert_equal(foreign_refused, True)


def test_should_refuse_cpu_capability_artifact_when_retained_bytes_change() raises:
    # Given: An exact synthetic snapshot artifact and a changed retained byte.
    var query = _cpu_query_fixture()
    var refused = False
    try:
        var bytes = encode_cpu_capability_evidence(query)
        var artifact = ArtifactReference(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "fixture-capability.json",
            String(len(bytes)),
            _digest(bytes),
        )
        bytes[len(bytes) - 1] = UInt8(0)
        # When: The same encoder sees a mismatched artifact/content pair.
        try:
            _ = encode_cpu_capabilities(query, artifact, bytes)
        except error:
            refused = error.exit_code() == 2
    except _:
        raise Error("cpu_capability_artifact_fixture_failed")
    # Then: No new capability result can authenticate the changed bytes.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
