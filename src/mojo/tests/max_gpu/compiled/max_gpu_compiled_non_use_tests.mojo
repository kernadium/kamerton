"""Pure CPU proof-admission controls; no native/runtime predicate inference."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.capability.max_gpu_compiled_non_use import (
    _require_build_owned_candidate_receipt,
    capture_max_gpu_compiled_non_use,
    max_compiled_route_candidate_artifacts,
    MaxGpuCompiledNonUseEvidence,
    bind_max_gpu_compiled_non_use,
)
from kamerton_mojo.runner.capability.max_gpu_link_evidence import (
    capture_max_gpu_link_closure,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityAssessment,
    MaxGpuCapabilityDisposition,
    MaxGpuPredicateObservation,
)
from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    unavailable_max_cache_query,
)
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuBoundRuntimeQuery,
)
from kamerton_mojo.runner.capability.max_gpu_query_evidence import (
    _append_max_capability_answer,
)
from kamerton_mojo.runner.capability.max_gpu_prospective_registration import (
    private_max_registration,
)
from tests.max_gpu.max_gpu_capability_facts_tests import (
    _assessment,
    _storage_observation,
)
from tests.max_gpu.query.max_gpu_query_binding_tests import (
    _artifact,
    _complete_topology_fixture,
)
from tests.max_gpu.max_gpu_capabilities_result_tests import _request
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    encode_private_max_gpu_complete_evidence,
)
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.max_gpu.query.max_gpu_capability_codec_test_support import (
    _test_complete_evidence,
    _test_result_bytes,
    _test_canonical,
    _test_field,
    _test_array,
    _test_text,
    _test_json,
)
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_refusal,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)


def test_should_refuse_receipt_when_caller_claim_is_not_qualified() raises:
    # Given: bytes with no qualified, build-owned artifact identity.
    var refused = False
    # When: the caller tries to admit those bytes as compiled proof.
    try:
        _require_build_owned_candidate_receipt(List(String("{}").as_bytes()))
    except error:
        refused = (
            error.message()
            == "max_compiled_route_artifact_not_admitted_candidate: no current compiled-route candidate is qualified. Complete current-image object/decode and closed-link qualification before adding build-owned evidence; caller receipts cannot supply it."
        )
    # Then: the unknown observation cannot become a negative.
    assert_equal(refused, True)


def test_should_keep_proof_unavailable_when_build_artifact_is_absent() raises:
    # Given: an actual CPU image/loaded-file snapshot, not a device query.
    var actual = capture_max_gpu_link_closure()
    if actual.failure_stage:
        raise Error("host_link_capture_failed:" + actual.failure_stage.value())
    # When: the build contains no qualified compiled-route receipt.
    var evidence = capture_max_gpu_compiled_non_use(actual)
    # Then: retain actual bytes and explicit absence, never a default false.
    # No current candidate is qualified; parser tests cannot populate this set.
    assert_equal(len(max_compiled_route_candidate_artifacts()), 0)
    assert_equal(len(evidence.current_link_bytes) > 0, True)
    assert_equal(len(evidence.receipt_bytes), 0)
    assert_equal(
        evidence.failure_stage.value(),
        "max_compiled_build_owned_evidence_not_installed: this build contains no compiled-route evidence. Keep capability observations unresolved until a current candidate is qualified and included by the controlled build; an arbitrary receipt is not a repair.",
    )


def test_should_keep_predicates_unknown_when_caller_claims_success() raises:
    # Given: unknown fixture facts and a caller-crafted success label.
    var observations = List[MaxGpuPredicateObservation]()
    for dtype in ["bf16", "fp16", "fp32"]:
        for kind in [
            "type_present",
            "library_accelerated",
            "native_matrix_core_on_this_device",
        ]:
            observations.append(
                MaxGpuPredicateObservation(
                    dtype,
                    kind,
                    MaxGpuCapabilityDisposition.unknown,
                    "host_fixture_only",
                    "host_fixture_only",
                )
            )
    var facts = MaxGpuCapabilityAssessment(
        "hip",
        0,
        "host_fixture_only",
        Optional[Int](),
        observations^,
        unavailable_max_cache_query(),
    )
    var claimed = MaxGpuCompiledNonUseEvidence(
        List(String("{}").as_bytes()),
        List[UInt8](),
        Optional[String](),
    )
    var refused = False
    # When: the binder checks the claim against the actual current image.
    try:
        bind_max_gpu_compiled_non_use(facts, claimed)
    except error:
        refused = (
            error.message() == "max_compiled_current_image_evidence_mismatch"
        )
    # Then: every independent fact remains unknown.
    assert_equal(refused, True)
    for fact in facts.predicates:
        assert_equal(
            fact.disposition == MaxGpuCapabilityDisposition.unknown, True
        )


def test_should_keep_unclaimed_answers_when_actual_binder_receives_failed_proof_stage() raises:
    # Given: Schema-only unknown predicates and exact failure-stage values, not hardware evidence.
    for stage in [
        String("max_compiled_build_owned_evidence_not_installed"),
        "max_compiled_route_non_matrix_decode_unresolved",
    ]:
        var facts = _assessment()
        var failed = MaxGpuCompiledNonUseEvidence(
            List(String("{}").as_bytes()), List[UInt8](), Optional(stage)
        )
        # When: The same binder called by production preparation handles the failed proof.
        try:
            bind_max_gpu_compiled_non_use(facts, failed)
        except _:
            raise Error("unexpected_failed_stage_binding:" + stage)
        # Then: Both required dtypes retain not_claimed library/native answers and exact missing proof.
        for index in [Int(1), 2, 7, 8]:
            var observation = facts.predicates[index]
            var bytes = List[UInt8]()
            var missing: String
            try:
                var query = PrivateMaxGpuBoundRuntimeQuery(
                    private_max_registration(
                        Optional(observation.dtype), observation.predicate_kind
                    ),
                    observation,
                )
                _append_max_capability_answer(bytes, query)
                missing = query.missing_proof()
            except _:
                raise Error("unexpected_failed_stage_encoding:" + stage)
            assert_equal(String(from_utf8=bytes), '"not_claimed"', stage)
            assert_equal(missing, "fixture_only:" + stage, stage)
        assert_equal(
            facts.predicates[0].detail_identifier, "fixture_only", stage
        )
        assert_equal(
            facts.predicates[6].detail_identifier, "fixture_only", stage
        )


def test_should_preserve_proven_details_when_an_unrelated_compiled_proof_fails() raises:
    # Given: Schema-only known observations with independently named existing proof details.
    var facts = _assessment()
    facts.predicates[1].disposition = MaxGpuCapabilityDisposition.unsupported
    facts.predicates[7].disposition = MaxGpuCapabilityDisposition.supported
    var before = facts.copy()
    var failed = MaxGpuCompiledNonUseEvidence(
        List[UInt8](),
        List[UInt8](),
        Optional(String("failed_compiled_proof_fixture")),
    )
    # When: Only the missing compiled proof is annotated by the production binder.
    try:
        bind_max_gpu_compiled_non_use(facts, failed)
    except _:
        raise Error("unexpected_proven_detail_binding_failure")
    # Then: Neither true nor false proof identifiers are rewritten by that unrelated failure.
    for index in [Int(0), 1, 6, 7]:
        assert_equal(
            facts.predicates[index].query_identifier,
            before.predicates[index].query_identifier,
        )
        assert_equal(facts.predicates[index].detail_identifier, "fixture_only")
    assert_equal(
        facts.predicates[1].disposition
        == MaxGpuCapabilityDisposition.unsupported,
        True,
    )
    assert_equal(
        facts.predicates[7].disposition
        == MaxGpuCapabilityDisposition.supported,
        True,
    )


def _assert_changed_storage_witness_refused(
    mut authority: PrivateMaxGpuCapabilityAuthority, refusal: RunnerJsonValue
) raises:
    # Mutating the witness but retaining its old digest is not bound evidence.
    authority.binding.facts.predicates[0].detail_identifier += ":changed"
    authority.binding.queries[
        2
    ].observation = authority.binding.facts.predicates[0]
    var rejected = False
    var request = _request()
    try:
        _authenticate_refusal(refusal, request, authority)
    except _:
        rejected = True
    assert_equal(rejected, True)


def test_should_authenticate_external_refusal_when_storage_failure_is_bound() raises:
    # Given: Schema-only completed/missing storage witnesses, never physical GPU claims.
    for case_id in [String("completed_failure"), "missing_observation"]:
        var binding = _complete_topology_fixture()
        var observation = _storage_observation("bf16", [UInt32(0), 0x3F80, 0])
        if case_id == "missing_observation":
            observation.disposition = MaxGpuCapabilityDisposition.unknown
            observation.detail_identifier = (
                "max_typed_storage_query_unavailable"
            )
        binding.facts.predicates[0] = observation
        binding.queries[2].observation = observation
        var bytes = _test_complete_evidence(binding)
        var artifact = _artifact(bytes)
        var result = _test_json(_test_result_bytes(binding, artifact, bytes))
        var rows = _test_array(_test_field(result, "predicate_rows"))
        var queries = _test_array(_test_field(_test_json(bytes), "queries"))
        var authority = PrivateMaxGpuCapabilityAuthority(
            binding^, artifact, bytes^
        )
        var refusal = _test_json(
            List(
                String(
                    '{"capability_predicate_id":"mojo.gpu_max.project_owned_max.bf16.type_present","explanation":"completed raw storage witness failed","predicate_value":false,"reason_code":"dtype_not_present"}'
                ).as_bytes()
            )
        )
        var admitted = True
        var request = _request()
        # When: The existing external report authenticator checks the exact advertised predicate.
        try:
            _authenticate_refusal(refusal, request, authority)
        except _:
            admitted = False
        # Then: Only bound false admits refusal; unknown discloses missing proof/null reference.
        assert_equal(admitted, case_id == "completed_failure", case_id)
        if case_id == "completed_failure":
            assert_equal(
                _test_text(_test_field(queries[2], "detail_identifier")),
                "max_typed_storage_raw_roundtrip_mismatch:expected=0,16256,32768:observed=0,16256,0",
            )
            assert_equal(
                _test_text(
                    _test_field(
                        _test_field(rows[2], "evidence_reference"),
                        "evidence_json_pointer",
                    )
                ),
                "/queries/2/predicate_value",
            )
            assert_equal(
                String(
                    from_utf8=_test_canonical(
                        _test_field(rows[2], "predicate_value")
                    )
                ),
                "false",
            )
            _assert_changed_storage_witness_refused(authority, refusal)
        else:
            assert_equal(
                _test_text(_test_field(rows[2], "predicate_value")),
                "not_claimed",
            )
            assert_equal(
                _test_text(_test_field(rows[2], "missing_proof")),
                "max_typed_storage_query_unavailable",
            )
            assert_equal(
                String(
                    from_utf8=_test_canonical(
                        _test_field(rows[2], "evidence_reference")
                    )
                ),
                "null",
            )


def test_should_refuse_false_advertisement_when_bound_storage_answer_is_true() raises:
    # Given: A schema-only true storage answer bound to its retained artifact.
    var binding = _complete_topology_fixture()
    var authority: PrivateMaxGpuCapabilityAuthority
    try:
        var bytes = _test_complete_evidence(binding)
        var artifact = _artifact(bytes)
        authority = PrivateMaxGpuCapabilityAuthority(binding^, artifact, bytes^)
    except _:
        raise Error("unexpected_true_storage_fixture_failure")
    var refused = False
    var request = _request()
    # When: A caller falsely attributes a negative to that exact true predicate.
    try:
        authority.authenticate_refusal(
            request.requested_execution(),
            "dtype_not_present",
            "mojo.gpu_max.project_owned_max.bf16.type_present",
            False,
        )
    except _:
        refused = True
    # Then: Presence is not the contained Bool; true cannot authorize a false refusal.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
