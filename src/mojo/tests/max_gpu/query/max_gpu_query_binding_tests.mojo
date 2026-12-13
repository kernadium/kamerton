"""Pure CPU private query joins. All capability literals are fixture-only.

Generated current metadata is real packaging input; synthetic producer/device/query literals
are negative/structural controls, not evidence of hardware or an accepted build.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    unavailable_max_gpu_topology,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
    bind_private_max_gpu_query,
)
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    encode_private_max_gpu_complete_evidence,
)
from kamerton_mojo.runner.capability.max_gpu_query_evidence import (
    _max_query_publication_status,
    encode_private_max_gpu_query_evidence,
    prospective_private_max_gpu_evidence_reference,
)
from kamerton_mojo.runner.capability.max_gpu_prospective_registration import (
    private_max_registration_rows,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.capability.max_gpu_current_producer import (
    _authenticate_max_capability_publication_columns,
    _MAX_CAPABILITY_ENGINE_PROTOCOL,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    capture_private_max_build_inputs,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    field,
    text,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RunnerJsonTokenKind,
    RunnerJsonValue,
    RequestedExecution,
)
from tests.max_gpu.max_gpu_capability_facts_tests import (
    _assessment,
    _explicit_complete_schema_assessment,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _fixture_executable_sha256,
    _value,
)
from tests.max_gpu.max_gpu_current_producer_tests import _unit_producer
from tests.max_gpu.query.max_gpu_query_reference_test_support import (
    fixture_max_reference_valid,
)


def _bind_fixture(
    facts: MaxGpuCapabilityAssessment,
    producer: MojoSnapshotProducerIdentity,
    executable_sha256: String,
) raises OperationFailure -> PrivateMaxGpuQueryBinding:
    var build = capture_private_max_build_inputs(native_cwd())
    return bind_private_max_gpu_query(
        facts,
        unavailable_max_gpu_topology(),
        encode_private_max_gpu_target_tuple(
            facts.api, facts.ordinal, facts.name
        ),
        build.routes[0],
        PrivateMaxGpuDeviceSelection(0, "hip", True, False),
        producer,
        executable_sha256,
        [
            "schema-fixture-engine",
            "capabilities",
            "--request",
            "schema-fixture-request.json",
            "--report",
            "schema-fixture-report.json",
        ],
        build.roster,
        build.routes,
    )


def _fixture_producer() raises -> MojoSnapshotProducerIdentity:
    var producer_value = _value(_fixture())
    try:
        return admit_mojo_snapshot_producer(producer_value)
    except error:
        raise Error("unexpected_literal_producer:" + error.message())


def _binding(complete: Bool) raises -> PrivateMaxGpuQueryBinding:
    var producer = _fixture_producer()
    var facts = (
        _explicit_complete_schema_assessment() if complete else _assessment()
    )
    try:
        return _bind_fixture(facts, producer, _fixture_executable_sha256())
    except error:
        raise Error("unexpected_literal_query_binding:" + error.message())


def _evidence(binding: PrivateMaxGpuQueryBinding) raises -> List[UInt8]:
    try:
        return encode_private_max_gpu_query_evidence(binding)
    except error:
        raise Error("unexpected_literal_query_encoding:" + error.message())


def _artifact(bytes: List[UInt8]) raises -> ArtifactReference:
    try:
        return ArtifactReference(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "schema-fixture-evidence.json",
            String(len(bytes)),
            _digest(bytes),
        )
    except error:
        raise Error("unexpected_literal_evidence_digest:" + error.message())


def _complete_topology_fixture() raises -> PrivateMaxGpuQueryBinding:
    var binding = _binding(True)
    for index in range(9):
        binding.topology[
            index
        ].query_identifier = "schema_fixture_topology_" + String(index)
        binding.topology[index].observation_scope = "schema_fixture_only"
        if index < 3:
            binding.topology[index].scalar = Optional(UInt64(index + 1))
        else:
            binding.topology[index].non_exposure_reason = Optional(
                String("schema_fixture_not_exposed")
            )
    return binding^


def test_should_require_all_nine_topology_observations_when_assembling_result() raises:
    # Given: complete fixture predicates, but nine explicitly unknown facts.
    var binding = _binding(True)
    var refusal = String("not_refused")
    # When: complete retained assessment production is attempted.
    try:
        _ = encode_private_max_gpu_complete_evidence(binding)
    except error:
        refusal = error.message()
    # Then: unknown is not synthesized into a not-exposed slot.
    assert_equal(refusal, "max_topology_observation_unavailable")


def test_should_bind_full_result_and_false_refusal_when_fixture_evidence_is_exact() raises:
    # Given: literal schema fixtures, never hardware observations.
    var binding = _complete_topology_fixture()
    var valid: Bool
    var wrong_reason_refused = False
    var bytes: List[UInt8]
    var artifact: ArtifactReference
    var result: RunnerJsonValue
    var routes: List[RequestedExecution]
    # When: the pure assembler and existing authority interface are exercised.
    try:
        bytes = encode_private_max_gpu_complete_evidence(binding)
        artifact = ArtifactReference(
            "capability_evidence",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "schema-fixture-evidence.json",
            String(len(bytes)),
            _digest(bytes),
        )
        result = _json_value(
            encode_private_max_capabilities_result(binding, artifact, bytes)
        )
        closed(
            result,
            [
                "dtype_denominator_id",
                "device_rows",
                "predicate_rows",
                "selftest_fixture_roster_sha256",
                "repeatability",
                "resident_forward_sequence",
                "training_state_residency",
            ],
        )
        var devices = array(field(result, "device_rows"))
        var dtypes = array(field(devices[0], "dtype_capabilities"))
        var predicates = array(field(result, "predicate_rows"))
        var topology = field(devices[0], "topology")
        closed(
            topology,
            [
                "compute_unit_count",
                "wave_width",
                "shared_memory_size",
                "cache_hierarchy",
            ],
        )
        valid = len(devices) == 1 and len(dtypes) == 2 and len(predicates) == 7
        var residency = canonical(field(result, "resident_forward_sequence"))
        valid = valid and residency == binding.training_state_residency_bytes
        var build = capture_private_max_build_inputs(native_cwd())
        routes = build.routes.copy()
    except error:
        raise Error(
            "unexpected_complete_schema_fixture_failure:" + error.message()
        )
    var authority = PrivateMaxGpuCapabilityAuthority(binding^, artifact, bytes^)
    try:
        authority.authenticate_capabilities(routes[0], artifact, result)
        authority.authenticate_refusal(
            routes[0],
            "library_acceleration_not_supported",
            "mojo.gpu_max.project_owned_max.bf16.library_accelerated",
            False,
        )
        try:
            authority.authenticate_refusal(
                routes[0],
                "dtype_not_present",
                "mojo.gpu_max.project_owned_max.bf16.library_accelerated",
                False,
            )
        except _:
            wrong_reason_refused = True
    except _:
        raise Error("unexpected_complete_schema_fixture_failure")
    # Then: exact closed joins pass, while a mismatched false reason fails.
    assert_equal(valid, True)
    assert_equal(wrong_reason_refused, True)


def test_should_keep_unknown_when_mandatory_query_observation_is_missing() raises:
    # Given: A private schema-only binding with unknown mandatory observations.
    var binding = _binding(False)
    var unknown: Bool
    var known: Bool
    var disclosed: Bool
    # When: The query assembler reads independent values and attempts evidence encoding.
    try:
        unknown = not Bool(binding.queries[0].value())
        known = binding.queries[2].value().value()
        var retained = _json_value(
            encode_private_max_gpu_query_evidence(binding)
        )
        var queries = array(field(retained, "queries"))
        disclosed = text(field(queries[0], "predicate_value")) == "not_claimed"
        disclosed = (
            disclosed
            and text(field(queries[0], "missing_proof")) == "fixture_only"
        )
    except error:
        raise Error("unexpected_missing_proof_fixture:" + error.message())
    # Then: known storage stays true; missing proof is disclosed, never coerced to false.
    assert_equal(unknown, True)
    assert_equal(known, True)
    assert_equal(disclosed, True)


def test_should_render_exact_six_field_rows_when_registration_is_prospective() raises:
    # Given: The existing private prospective registration roster, not selected registration.
    var valid: Bool
    # When: Each row is projected through its closed six-field schema.
    try:
        var rows = private_max_registration_rows()
        valid = len(rows) == 7
        for index in range(7):
            var row = rows[index].canonical_row()
            closed(
                row,
                [
                    "provider_route_id",
                    "dtype",
                    "predicate_kind",
                    "predicate_id",
                    "evaluation_classification",
                    "unsupported_reason_code",
                ],
            )
            valid = (
                valid
                and text(field(row, "predicate_id")) == rows[index].predicate_id
            )
            valid = valid and text(field(row, "evaluation_classification")) == (
                "compile_target" if rows[index].kind
                == "native_matrix_core_on_this_device" else "runtime_query"
            )
        valid = valid and not rows[6].dtype
        valid = (
            valid
            and rows[6].query_id
            == "mojo.gpu_max.project_owned_max.runtime_query.target_identity_observed"
        )
    except error:
        raise Error("unexpected_literal_registration:" + error.message())
    # Then: All ten rows retain exact predicate identifiers and evaluation classifications.
    assert_equal(valid, True)


def test_should_bind_exact_eleven_field_reference_when_private_fixture_evidence_matches() raises:
    # Given: Private fixture evidence with exact retained artifact bytes and digest.
    var binding = _binding(True)
    var bytes = _evidence(binding)
    var artifact = _artifact(bytes)
    var checks = List[Bool]()
    # When: The assembler joins each query to its prospective evidence reference.
    try:
        var retained = _json_value(bytes)
        checks.append(canonical(retained) == bytes)
        checks.append(
            text(field(retained, "publication_status")) == "unselected"
        )
        checks.append(
            text(field(retained, "schema")) == "kamerton.mojo_max_query/v1"
        )
        var queries = array(field(retained, "queries"))
        checks.append(len(queries) == 7)
        for index in range(7):
            var reference = prospective_private_max_gpu_evidence_reference(
                binding, index, artifact, bytes
            )
            checks.append(
                fixture_max_reference_valid(
                    binding, index, reference, queries[index]
                )
            )
        checks.append(
            field(queries[0], "predicate_value").tokens()[0].kind()
            == RunnerJsonTokenKind.boolean_false
        )
        checks.append(
            field(queries[2], "predicate_value").tokens()[0].kind()
            == RunnerJsonTokenKind.boolean_true
        )
        checks.append(
            len(array(field(retained, "training_state_residency"))) == 2
        )
        checks.append(
            text(field(retained, "selftest_fixture_roster_sha256"))
            == binding.full_roster_sha256
        )
    except error:
        raise Error("unexpected_literal_evidence_join:" + error.message())
    # Then: Closed references, values, residency and roster identity match the fixture only.
    var labels: List[String] = [
        "canonical_query_artifact",
        "publication_status",
        "schema",
        "query_count",
        "reference_0",
        "reference_1",
        "reference_2",
        "reference_3",
        "reference_4",
        "reference_5",
        "reference_6",
        "false_library",
        "true_storage",
        "residency_rows",
        "roster_digest",
    ]
    assert_equal(len(checks), len(labels))
    for index in range(len(checks)):
        assert_equal(checks[index], True, labels[index])


def test_should_refuse_when_observation_registration_device_argv_roster_or_producer_changes() raises:
    # Given: Six independent mutations of a complete private schema binding.
    var rejected = 0
    # When: The pure evidence encoder validates every mutated join.
    for variant in range(6):
        var binding = _binding(True)
        if variant == 0:
            binding.queries[0].observation.detail_identifier = "changed_fixture"
        elif variant == 1:
            binding.queries[0].registration.query_id = "changed_fixture"
        elif variant == 2:
            binding.facts.name = "changed_fixture"
        elif variant == 3:
            binding.producer_argv[1] = "forward"
        elif variant == 4:
            binding.full_roster_bytes.append(32)
        else:
            binding.producer_sha256 = String("5") * 64
        try:
            _ = encode_private_max_gpu_query_evidence(binding)
        except _:
            rejected += 1
    # Then: All six bindings refuse without creating query evidence.
    assert_equal(rejected, 6)


def test_should_publish_executable_digest_as_producer_identity_when_query_is_bound() raises:
    # Given: A schema binding whose producer names the fixture executable digest.
    var binding = _binding(True)
    var published: String
    var detail: List[UInt8]
    # When: The retained query evidence is encoded.
    var bytes = _evidence(binding)
    try:
        var retained = _json_value(bytes)
        published = text(field(retained, "producer_identity_sha256"))
        detail = canonical(field(retained, "producer_identity"))
    except error:
        raise Error("unexpected_literal_producer_digest:" + error.message())
    # Then: The digest is the executable's, and the composite stays as detail.
    assert_equal(published, _fixture_executable_sha256())
    assert_equal(detail == binding.producer_bytes, True)


def test_should_refuse_query_binding_when_producer_names_another_executable() raises:
    # Given: The fixture producer and a different running-executable digest.
    var producer = _fixture_producer()
    var facts = _explicit_complete_schema_assessment()
    var refusal = String("not_refused")
    # When: The query binding joins the producer to that executable.
    try:
        _ = _bind_fixture(facts, producer, String("5") * 64)
    except error:
        refusal = error.message()
    # Then: The binding refuses instead of publishing a mismatched producer.
    assert_equal(refusal, "max_query_producer_executable_mismatch")


def test_should_refuse_when_retained_evidence_is_tampered_despite_matching_new_hash() raises:
    # Given: Retained private evidence with appended whitespace and a recomputed artifact hash.
    var binding = _binding(True)
    var bytes = _evidence(binding)
    bytes.append(32)
    var artifact = _artifact(bytes)
    var refusal = String("not_refused")
    # When: The prospective reference assembler authenticates bytes against their binding.
    try:
        _ = prospective_private_max_gpu_evidence_reference(
            binding, 0, artifact, bytes
        )
    except error:
        refusal = error.message()
    # Then: Changed bytes refuse as retained evidence identity mismatch.
    assert_equal(refusal, "max_query_retained_evidence_identity_mismatch")


def test_should_refuse_publication_columns_when_candidate_mode_is_forged() raises:
    # Given: synthetic candidate producer columns, not an observed current PID.
    var producer = _unit_producer(_fixture())
    var refusal = String("not_refused")
    # When: the same production publication join sees a forged selected flag.
    try:
        _authenticate_max_capability_publication_columns(
            producer, producer.bytes(), _MAX_CAPABILITY_ENGINE_PROTOCOL, True
        )
    except error:
        refusal = error.message()
    # Then: the mode rule fires independently of fixture generation/build defines.
    assert_equal(refusal, "max_query_retained_binding_changed")


def test_should_report_catalog_selection_when_authenticated_status_flag_changes() raises:
    # Given: Both possible flags from the existing authenticated catalog binding.
    var selected_flags: List[Bool] = [False, True]
    var expected: List[String] = ["unselected", "selected"]
    # When: The same field formatter used by the evidence encoder receives each flag.
    for index in range(len(selected_flags)):
        var status = _max_query_publication_status(selected_flags[index])
        # Then: The output is truthful neutral vocabulary, not private or a qualification claim.
        assert_equal(status, expected[index])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
