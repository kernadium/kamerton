"""CPU-only successor result/report controls over explicit schema fixtures.

No fixture literal is a device observation or selected registry admission.
"""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.canonical_json import _append_ascii
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerExecutionResult,
    RunnerInputPayload,
    RunnerOutputPayload,
    _RUNNER_EXECUTION_ADMISSION,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_current_producer import (
    _authenticate_max_capability_publication_columns,
    _MAX_CAPABILITY_ENGINE_PROTOCOL,
)
from tests.runner.runner_snapshot_producer_identity_tests import _fixture
from tests.max_gpu.max_gpu_current_producer_tests import _unit_producer
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    encode_private_max_gpu_complete_evidence,
)
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
    encode_failure_report,
)
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_runner_result,
    _authenticate_protocol_error,
    _authenticate_reached_route,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.operation_failure import (
    _admit_training_recipe_dtype,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.request.request_identity import (
    _append_execution,
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    private_max_build_routes,
)
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue
from tests.max_gpu.query.max_gpu_query_binding_tests import (
    _artifact,
    _complete_topology_fixture,
    _binding,
)
from tests.ordinary.ordinary_forward_tests import _request as _forward_request
from tests.runner.runner_dispatch_test_support import _parse
from tests.max_gpu.query.max_gpu_capability_codec_test_support import (
    _test_complete_evidence,
    _test_result_bytes,
    _test_identity,
    _test_canonical,
    _test_field,
    _test_array,
    _test_text,
    _test_json,
    _test_failure_report,
    _test_parse_report,
    _test_protocol_error,
    _test_admit_recipe,
)


def _request() raises -> EngineRequest:
    var bytes = List[UInt8]()
    _append_ascii(
        bytes,
        '{"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0","expected_outputs":[{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json","name":"capability_evidence","path":"schema-fixture-evidence.json"}],"inputs":[],"output_directory":"schema-fixture-output","request_id":"schema-fixture-capabilities","requested_execution":',
    )
    var routes = private_max_build_routes()
    _append_execution(bytes, routes[0])
    _append_ascii(bytes, ',"verb":"capabilities"}')
    try:
        return parse_request(bytes)
    except _:
        raise Error("invalid_capability_request_fixture")


def test_should_authenticate_capability_report_when_complete_fixture_is_bound() raises:
    # Given: independently named schema fixtures, not observed hardware facts.
    var binding = _complete_topology_fixture()
    var bytes: List[UInt8]
    try:
        bytes = encode_private_max_gpu_complete_evidence(binding)
    except _:
        raise Error("invalid_complete_evidence_fixture")
    var artifact = _artifact(bytes)
    var capabilities: RunnerJsonValue
    try:
        capabilities = _json_value(
            encode_private_max_capabilities_result(binding, artifact, bytes)
        )
    except _:
        raise Error("invalid_capability_result_fixture")
    var request = _request()
    var outputs = List[RunnerOutputPayload]()
    outputs.append(
        RunnerOutputPayload(request.expected_outputs()[0], bytes.copy())
    )
    var authority = PrivateMaxGpuCapabilityAuthority(binding^, artifact, bytes^)
    var valid: Bool
    # When: the real encoder and existing generic report validator are composed.
    try:
        var identity = _authenticate_request_identity(request)
        var report = encode_success_report(
            request,
            identity.sha256(),
            outputs,
            capabilities=Optional(capabilities.copy()),
        )
        var result = RunnerExecutionResult(
            0,
            request.requested_execution(),
            outputs^,
            report^,
            _RUNNER_EXECUTION_ADMISSION,
        )
        _authenticate_runner_result(request, identity, result, authority)
        valid = True
    except _:
        raise Error("invalid_capability_report_fixture")
    # Then: the exact report/result/evidence/authority joins are accepted.
    assert_equal(valid, True)


def test_should_refuse_invalid_complete_evidence_when_topology_fixture_is_mutated() raises:
    # Given: complete literal facts and adjacent source-contract mutations.
    var cases: List[String] = [
        "zero_scalar",
        "partial_capacity",
        "changed_slot",
        "mixed_nonexposure",
    ]
    # When: each mutation is passed through the actual complete encoder.
    for case_id in cases:
        var binding = _complete_topology_fixture()
        if case_id == "zero_scalar":
            binding.topology[0].scalar = Optional(UInt64(0))
        elif case_id == "partial_capacity":
            binding.topology[3].non_exposure_reason = Optional[String]()
            binding.topology[3].bytes_per_instance = Optional(UInt64(1))
        elif case_id == "changed_slot":
            binding.topology[0].slot_identifier = "wave_width"
        else:
            binding.topology[0].non_exposure_reason = Optional(
                String("schema_fixture_not_exposed")
            )
        var refusal = String("not_refused")
        try:
            _ = encode_private_max_gpu_complete_evidence(binding)
        except error:
            refusal = error.message()
        # Then: invalid values stay distinct from honest unknown facts.
        assert_equal(refusal, "max_topology_observation_invalid", case_id)


def test_should_refuse_changed_capabilities_when_retained_fixture_is_exact() raises:
    # Given: an exact retained fixture and a different result body.
    var binding = _complete_topology_fixture()
    var bytes: List[UInt8]
    var changed: RunnerJsonValue
    try:
        bytes = encode_private_max_gpu_complete_evidence(binding)
        var empty: List[UInt8] = [123, 125]
        changed = _json_value(empty)
    except _:
        raise Error("invalid_authority_fixture")
    var artifact = _artifact(bytes)
    var authority = PrivateMaxGpuCapabilityAuthority(binding^, artifact, bytes^)
    var routes = private_max_build_routes()
    var refused = False
    # When: the exact existing authority interface receives the mutation.
    try:
        authority.authenticate_capabilities(routes[0], artifact, changed)
    except _:
        refused = True
    # Then: a correct artifact cannot authenticate an unrelated result body.
    assert_equal(refused, True)


def test_should_refuse_publication_columns_when_unit_producer_source_is_unobserved() raises:
    # Given: synthetic producer columns and a distinct unit source binding.
    # These are parser/join fixtures, not manufactured actual-PID authentication.
    var producer = _unit_producer(_fixture())
    var other_source = List(
        String("different-synthetic-source-columns").as_bytes()
    )
    var refusal = String("not_refused")
    # When: the same production publication join compares the source columns.
    try:
        _authenticate_max_capability_publication_columns(
            producer, other_source, _MAX_CAPABILITY_ENGINE_PROTOCOL, False
        )
    except error:
        refusal = error.message()
    # Then: refusal belongs to source identity, not missing compile-time defines.
    assert_equal(
        refusal, "max_query_registered_producer_not_actual_current_image"
    )


def test_should_disclose_missing_proof_when_fixture_acceleration_is_unknown() raises:
    # Given: typed schema-only observations and independently complete topology slots.
    var binding = _binding(False)
    var topology = _complete_topology_fixture()
    binding.topology = topology.topology.copy()
    # When: the same evidence/result encoder handles actual Unknown rather than a default false.
    var bytes = _test_complete_evidence(binding)
    var result = _test_json(
        _test_result_bytes(binding, _artifact(bytes), bytes)
    )
    var rows = _test_array(_test_field(result, "predicate_rows"))
    var devices = _test_array(_test_field(result, "device_rows"))
    var dtypes = _test_array(_test_field(devices[0], "dtype_capabilities"))
    # Then: six dtype answers remain distinct, with each unresolved proof named.
    assert_equal(len(dtypes), 2)
    assert_equal(len(rows), 7)
    assert_equal(
        _test_text(_test_field(rows[0], "predicate_value")), "not_claimed"
    )
    assert_equal(
        _test_text(_test_field(rows[0], "missing_proof")), "fixture_only"
    )
    assert_equal(
        String(
            from_utf8=_test_canonical(
                _test_field(rows[0], "evidence_reference")
            )
        ),
        "null",
    )
    assert_equal(
        _test_text(_test_field(dtypes[0], "library_accelerated")), "not_claimed"
    )


def test_should_refuse_unclaimed_false_when_schema_fixture_has_no_negative_proof() raises:
    # Given: a fixture's unresolved library answer, never a hardware observation.
    var binding = _binding(False)
    var topology = _complete_topology_fixture()
    binding.topology = topology.topology.copy()
    var bytes = _test_complete_evidence(binding)
    var authority = PrivateMaxGpuCapabilityAuthority(
        binding^, _artifact(bytes), bytes^
    )
    var refused = False
    var request = _request()
    # When: a caller attempts to use not_claimed as an evidenced false capability refusal.
    try:
        authority.authenticate_refusal(
            request.requested_execution(),
            "library_acceleration_not_supported",
            "mojo.gpu_max.project_owned_max.bf16.library_accelerated",
            False,
        )
    except _:
        refused = True
    # Then: missing proof cannot become a boolean negative.
    assert_equal(refused, True)


def test_should_refuse_missing_reason_when_not_claimed_fixture_is_blank() raises:
    # Given: otherwise matching synthetic observations with no named missing proof.
    var binding = _binding(False)
    binding.queries[0].observation.detail_identifier = " "
    var refused = False
    # When: the existing typed answer join validates its missing-proof field.
    try:
        _ = binding.queries[0].missing_proof()
    except _:
        refused = True
    # Then: neither a blank reason nor a missing observation supplies an answer.
    assert_equal(refused, True)


def test_should_emit_fixed_recipe_error_when_recognized_fp16_is_requested() raises:
    # Given: A current ordinary request and one recognized FP16 declaration injected as bytes.
    var baseline = _forward_request(False, "bf16", List[RunnerInputPayload]())
    var configured = String(from_utf8=_test_canonical(baseline.configuration()))
    var identity = _test_identity(baseline)
    var original = String(from_utf8=identity.canonical_bytes())
    for scope in [String("requested"), "configuration"]:
        for dtype in [
            String("compute"),
            "storage",
            "master",
            "accumulation",
        ]:
            var previous = (
                "bf16" if dtype == "compute" or dtype == "storage" else "fp32"
            )
            var before = '"' + dtype + '_dtype":"' + previous + '"'
            var after = '"' + dtype + '_dtype":"fp16"'
            var changed = configured.replace(before, after)
            var source = original.replace(configured, changed)
            if scope == "requested":
                source = original.replace(before, after).replace(
                    changed, configured
                )
            var request = _parse(source)
            var refused = False
            # When: The ordinary admission and failure encoder consume that captured request.
            try:
                _admit_training_recipe_dtype(request)
            except failure:
                var observed = _test_parse_report(
                    _test_failure_report(
                        request,
                        _test_identity(request).sha256(),
                        failure,
                    )
                )
                _test_protocol_error(
                    observed.protocol_error, request, observed.exit_code
                )
                refused = (
                    observed.exit_code == 2
                    and observed.status == "usage_or_configuration_error"
                    and len(observed.outputs) == 0
                    and String(from_utf8=_test_canonical(observed.refusal))
                    == "null"
                    and String(from_utf8=_test_canonical(observed.capabilities))
                    == "null"
                )
                assert_equal(
                    _test_text(
                        _test_field(observed.protocol_error, "reason_code")
                    ),
                    "fp16_not_in_training_recipe",
                    scope + ":" + dtype,
                )
            # Then: Each scope yields only the fixed recipe error, never a hardware predicate.
            assert_equal(refused, True, scope + ":" + dtype)


def test_should_preserve_recipe_when_bf16_or_fp32_declarations_are_unchanged() raises:
    # Given: Current non-FP16 ordinary request/configuration pairs.
    for dtype in [String("bf16"), "fp32"]:
        var request = _forward_request(False, dtype, List[RunnerInputPayload]())
        # When: The same recipe guard checks both declaration surfaces.
        _test_admit_recipe(request)
        # Then: The successor neither removes nor substitutes these existing routes.
        assert_equal(request.requested_execution().compute_dtype(), dtype)
        assert_equal(request.requested_execution().storage_dtype(), dtype)


def test_should_keep_recipe_reason_when_cache_disposition_extends_diagnostic() raises:
    # Given: A captured FP16 declaration and the existing nonconsumed-cache diagnostic suffix.
    var identity = _test_identity(_request())
    var source = String(from_utf8=identity.canonical_bytes()).replace(
        '"compute_dtype":"bf16"', '"compute_dtype":"fp16"'
    )
    var request = _parse(source)
    var reason = String("not_refused")
    # When: The ordinary error gains cache disposition before failure publication.
    try:
        _admit_training_recipe_dtype(request)
    except failure:
        var observed = _test_parse_report(
            _test_failure_report(
                request,
                _test_identity(request).sha256(),
                failure.with_cache_disposition(False),
            )
        )
        reason = _test_text(_test_field(observed.protocol_error, "reason_code"))
    # Then: Diagnostic wording never changes the fixed structured recipe reason.
    assert_equal(reason, "fp16_not_in_training_recipe")


def test_should_refuse_recipe_reason_when_exit_or_declaration_is_forged() raises:
    # Given: A BF16 request and a structured FP16 error unsupported by that request.
    var request = _request()
    for code in [Int32(1), Int32(2), Int32(5)]:
        var refused = False
        # When: The existing report validator authenticates the claimed reason.
        try:
            _authenticate_reached_route(
                "fp16_not_in_training_recipe", Optional[String](), request, code
            )
        except _:
            refused = True
        # Then: Neither a false recipe declaration nor another exit class authenticates it.
        assert_equal(refused, True, String(code))


def test_should_refuse_other_error_when_recognized_fp16_requires_fixed_reason() raises:
    # Given: A recognized request-scope FP16 declaration, not a hardware claim.
    var identity = _test_identity(_request())
    var source = String(from_utf8=identity.canonical_bytes()).replace(
        '"compute_dtype":"bf16"', '"compute_dtype":"fp16"'
    )
    var request = _parse(source)
    for reason in [String("usage_or_configuration_error"), "failed"]:
        var refused = False
        # When: The report substitutes another reason despite the recognized recipe error.
        try:
            _authenticate_reached_route(
                reason, Optional[String](), request, Int32(2)
            )
        except _:
            refused = True
        # Then: The fixed reason is mandatory, not just an accepted alternative.
        assert_equal(refused, True, reason)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
