"""Device-free controls; literal capabilities provide no hardware/replay proof."""

from std.memory import bitcast
from std.testing import assert_equal, TestSuite
from kamerton_mojo.configuration.admission import (
    parse_configuration,
    validate_configuration,
)
from kamerton_mojo.configuration.admission import _configuration_sha256
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    NumericDataType,
)
from kamerton_mojo.engine.device_backend import (
    ModelExecutionFailure,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_execution_routes import (
    MaxGpuForwardRoute,
    max_gpu_forward_numeric_route_admitted,
    max_gpu_forward_target_route_admitted,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_result import (
    MaxGpuExecutionError,
)
from kamerton_mojo.kernels.core.forward_kernels import (
    load_storage_fp32,
    round_fp32_to_storage,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.capability.max_gpu_capability_authority import (
    PrivateMaxGpuCapabilityAuthority,
)
from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
    PrivateMaxGpuBoundRuntimeQuery,
    _private_max_device_key,
    _private_max_producer_bytes,
    _private_max_residency_metadata_bytes,
    _private_max_repeatability_bytes,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    unavailable_max_gpu_topology,
)
from kamerton_mojo.runner.device.target_tuple import (
    encode_private_max_gpu_target_tuple,
)
from kamerton_mojo.runner.capability.max_gpu_prospective_registration import (
    private_max_registration_rows,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.operation_failure import _model_failure
from kamerton_mojo.runner.report.report_parsing import _status_for_exit
from kamerton_mojo.runner.request.request_identity import _append_execution
from kamerton_mojo.runner.request.request_parsing import (
    _parse_execution,
    _TokenCursor,
)
from kamerton_mojo.runner.selftest.selftest_max_gpu_build_inputs import (
    private_max_build_routes,
)
from kamerton_mojo.runner.snapshot.snapshot_json import closed
from kamerton_mojo.runner.types import RequestedExecution
from kamerton_mojo.runner.errors import (
    RunnerRequestError,
    RunnerDispatchError,
)
from tests.byte_support import _bytes
from tests.configuration.configuration_codec_support import (
    _retained_training_configuration,
)
from tests.max_gpu.query.max_gpu_query_binding_tests import _artifact
from tests.max_gpu.max_gpu_capability_facts_tests import (
    _explicit_complete_schema_assessment,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _fixture_executable_sha256,
    _value,
)
from tests.max_gpu.query.max_gpu_capability_codec_test_support import (
    _test_complete_evidence,
    _test_result_bytes,
    _test_json,
    _test_field,
    _test_array,
    _test_text,
    _test_canonical,
)


def _parse_profile(
    source: String,
) raises RunnerRequestError -> RequestedExecution:
    var cursor: _TokenCursor
    try:
        cursor = _TokenCursor(_json_value(_bytes(source)).tokens())
    except _:
        raise RunnerRequestError.format
    var result = _parse_execution(cursor)
    if not cursor.at_end():
        raise RunnerRequestError.schema
    return result


def _residency() raises -> List[UInt8]:
    try:
        return _private_max_residency_metadata_bytes(private_max_build_routes())
    except _:
        raise Error("invalid_residency_fixture")


def _repeatability(bytes: List[UInt8]) raises -> List[UInt8]:
    try:
        return _private_max_repeatability_bytes(bytes)
    except _:
        raise Error("repeatability_denominator_refused")


def _profile() raises -> String:
    var bytes = List[UInt8]()
    var routes = private_max_build_routes()
    _append_execution(bytes, routes[0])
    return String(from_utf8=bytes)


def _literal_private_binding() raises -> PrivateMaxGpuQueryBinding:
    # No generated fixture, current build identity, public registration, or
    # hardware observation is asserted by these literal structural controls.
    var facts = _explicit_complete_schema_assessment()
    var topology = unavailable_max_gpu_topology()
    for index in range(9):
        topology[index].query_identifier = "schema_fixture_topology_" + String(
            index
        )
        topology[index].observation_scope = "schema_fixture_only"
        if index < 3:
            topology[index].scalar = Optional(UInt64(index + 1))
        else:
            topology[index].non_exposure_reason = Optional(
                String("schema_fixture_not_exposed")
            )
    var producer_value = _value(_fixture())
    try:
        var producer = _private_max_producer_bytes(
            admit_mojo_snapshot_producer(producer_value)
        )
        var key = _private_max_device_key(
            facts,
            encode_private_max_gpu_target_tuple(
                facts.api, facts.ordinal, facts.name
            ),
        )
        var registrations = private_max_registration_rows()
        var queries = List[PrivateMaxGpuBoundRuntimeQuery]()
        for index in range(6):
            for fact_index in range(9):
                ref observation = facts.predicates[fact_index]
                if (
                    observation.dtype == registrations[index].dtype.value()
                    and observation.predicate_kind == registrations[index].kind
                ):
                    queries.append(
                        PrivateMaxGpuBoundRuntimeQuery(
                            registrations[index], observation
                        )
                    )
        var roster = _bytes("{}")
        var residency = _private_max_residency_metadata_bytes(
            private_max_build_routes()
        )
        return PrivateMaxGpuQueryBinding(
            facts.copy(),
            topology.copy(),
            key^,
            producer.copy(),
            _fixture_executable_sha256(),
            [
                "schema-fixture-engine",
                "capabilities",
                "--request",
                "schema-fixture-request.json",
                "--report",
                "schema-fixture-report.json",
            ],
            queries^,
            registrations[6],
            roster.copy(),
            _digest(roster),
            residency^,
            False,
        )
    except _:
        raise Error("invalid_literal_private_binding")


def test_should_require_all_eleven_fields_when_profile_has_no_selector() raises:
    # Given: The real prospective build route, with no numerical selector.
    var source = _profile()
    # When: The complete profile is round-tripped and each mandatory member is omitted.
    var admitted: RequestedExecution
    try:
        admitted = _parse_profile(source)
    except error:
        raise Error("complete_profile_refused:" + error.identifier())
    var bytes = List[UInt8]()
    _append_execution(bytes, admitted)
    assert_equal(String(from_utf8=bytes), source)
    var fields: List[String] = [
        '"engine_id":"mojo"',
        '"backend_id":"gpu_max"',
        '"provider_id":"project_owned_max"',
        '"configuration_id":"mojo_gpu_max_bf16"',
        '"target_id":"gpu"',
        '"device_id":"hip_gpu0"',
        '"master_dtype":"fp32"',
        '"compute_dtype":"bf16"',
        '"accumulation_dtype":"fp32"',
        '"storage_dtype":"bf16"',
        '"materialization_permission":"forbid"',
    ]
    # Then: Every omitted member produces the exact schema refusal, not an inferred default.
    for member in fields:
        var omitted = source.replace(member + ",", "").replace("," + member, "")
        var refused = False
        try:
            _ = _parse_profile(omitted)
        except error:
            refused = error == RunnerRequestError.schema
        assert_equal(refused, True, member)


def test_should_refuse_extra_selectors_when_profile_is_closed() raises:
    # Given: Two execution_mode values and a repeatability field outside the closed profile schema.
    var source = _profile()
    # When: Each selector is inserted into an otherwise admitted profile.
    for member in [
        '"execution_mode":"strict",',
        '"execution_mode":"performance",',
        '"repeatability":"repeatable",',
    ]:
        var refused = False
        try:
            _ = _parse_profile(source.replace("{", "{" + member))
        except error:
            refused = error == RunnerRequestError.schema
        # Then: None is an accepted execution-configuration field.
        assert_equal(refused, True, member)


def test_should_round_trip_configuration_and_refuse_selectors_when_identity_is_current() raises:
    # Given: The current eleven-field configuration built from literal test values.
    var bytes: List[UInt8]
    var sha: String
    var repeated: List[UInt8]
    # When: Its actual serialization is admitted and replacement members are injected.
    try:
        bytes = serialize_configuration(_retained_training_configuration())
        sha = _configuration_sha256(bytes)
        var parsed = parse_configuration(bytes, UInt64(len(bytes)), sha)
        repeated = serialize_configuration(validate_configuration(parsed))
    except _:
        raise Error("mode_less_configuration_round_trip_failed")
    # Then: The current identity is stable and injections fail at configuration syntax.
    assert_equal(len(bytes), 834)
    assert_equal(
        sha, "2a57f098542976304cef4febc2c941bb74475be48126605f6f49007622ea95e5"
    )
    assert_equal(repeated, bytes)
    var source = String(from_utf8=bytes)
    for member in [
        '"execution_mode":"strict",',
        '"repeatability":"repeatable",',
    ]:
        var changed = _bytes(
            source.replace('"master_dtype"', member + '"master_dtype"')
        )
        var refused = False
        try:
            var sha = _configuration_sha256(changed)
            var parsed = parse_configuration(changed, UInt64(len(changed)), sha)
            _ = validate_configuration(parsed)
        except error:
            refused = error == ConfigurationError.syntax
        assert_equal(refused, True, member)


def test_should_keep_finite_checks_and_exit_three_when_mode_is_absent() raises:
    # Given: Exact NaN, infinity and smallest-subnormal payloads in both supported dtypes.
    var status_failure = ModelExecutionFailure.from_status(STATUS_NON_FINITE)
    assert_equal(status_failure.exit_code(), 3)
    assert_equal(status_failure.message(), "model_execution:non_finite")
    var failure = _model_failure(status_failure)
    assert_equal(failure.exit_code(), 3)
    assert_equal(failure.message(), "model_execution:non_finite")
    # When: Subnormal payloads pass through storage-dtype loading and rounding helpers.
    var fp32 = load_storage_fp32[DType.float32](
        bitcast[DType.float32](UInt32(1))
    )
    var bf16 = load_storage_fp32[DType.bfloat16](
        bitcast[DType.bfloat16](UInt16(1))
    )
    var rounded_bf16 = round_fp32_to_storage[DType.bfloat16](bf16)
    # Then: Nonfinite exit code stays three and finite subnormals retain all bits.
    assert_equal(bitcast[DType.uint32](fp32), UInt32(1))
    assert_equal(bitcast[DType.uint32](bf16), UInt32(0x10000))
    assert_equal(bitcast[DType.uint16](rounded_bf16), UInt16(1))
    assert_equal(_status_for_exit(3), "non_finite")


def test_should_preserve_route_denominator_and_order_when_declaring_unassessed() raises:
    # Given: Residency metadata for both real build routes.
    var residency = _residency()
    # When: The declaration encoder captures that exact denominator.
    var residents = _test_array(_test_json(residency))
    var encoded = _repeatability(residency)
    var declarations = _test_array(_test_json(encoded))
    # Then: Each corresponding declaration remains repeatable and not assessed.
    assert_equal(_test_canonical(_test_json(encoded)), encoded)
    assert_equal(len(declarations), 2)
    for index in range(2):
        ref row = declarations[index]
        try:
            closed(row, ["resolved_execution", "declaration", "status"])
        except _:
            raise Error("invalid_unassessed_metadata_fixture")
        assert_equal(_test_text(_test_field(row, "declaration")), "repeatable")
        assert_equal(_test_text(_test_field(row, "status")), "not_assessed")
        assert_equal(
            _test_canonical(_test_field(row, "resolved_execution")),
            _test_canonical(
                _test_field(residents[index], "resolved_execution")
            ),
        )


def test_should_refuse_default_declaration_when_route_denominator_changes() raises:
    # Given: The exact admitted residency bytes and independent denominator faults.
    var source = String(from_utf8=_residency())
    var cases: List[String] = [
        "[]",
        source.replace("mojo_gpu_max_bf16", "mojo_gpu_max_bf16_strict"),
        source.replace('"implemented"', '"not_assessed"'),
        source.replace(
            '"master_dtype"', '"execution_mode":"strict","master_dtype"'
        ),
    ]
    # When: Each faulty denominator is submitted directly to the production encoder.
    # Then: The exact denominator refusal is returned before a declaration is emitted.
    for changed in cases:
        var refusal = String("")
        try:
            _ = _private_max_repeatability_bytes(_bytes(changed))
        except error:
            refusal = error.message()
        assert_equal(refusal, "max_query_build_roster_denominator_mismatch")


def test_should_reject_assessed_or_changed_claims_when_exact_capability_authority_is_used() raises:
    # Given: Actual codecs over explicit non-hardware schema fixtures.
    var binding = _literal_private_binding()
    var evidence = _test_complete_evidence(binding)
    var artifact = _artifact(evidence)
    var result = String(
        from_utf8=_test_result_bytes(binding, artifact, evidence)
    )
    var routes = private_max_build_routes()
    # When: Exact metadata is authenticated, followed by each changed claim.
    var authority = PrivateMaxGpuCapabilityAuthority(
        binding^, artifact, evidence^
    )
    var original = _test_json(_bytes(result))
    try:
        authority.authenticate_capabilities(routes[0], artifact, original)
    except _:
        raise Error("new_capability_metadata_not_authenticated")
    var cases: List[String] = [
        result.replace('"not_assessed"', '"assessed"'),
        result.replace('"repeatable"', '"not_repeatable"'),
        result.replace(
            '"declaration":"repeatable",',
            '"declaration":"repeatable","evidence":[],',
        ),
        result.replace('"repeatability":', '"execution_mode":'),
    ]
    # Then: Unsupported claims cannot be normalized to the default.
    for changed in cases:
        var refused = False
        var value = _test_json(_bytes(changed))
        try:
            authority.authenticate_capabilities(routes[0], artifact, value)
        except error:
            refused = error == RunnerDispatchError.invalid_result
        assert_equal(refused, True)


def test_should_preserve_dtype_admission_and_max_exit_three_when_no_mode_exists() raises:
    # Given: The two declared build profiles and their real typed configuration.
    for execution in private_max_build_routes():
        var route: MaxGpuForwardRoute
        try:
            var requested_route = execution.route()
            var configuration = ExecutionConfiguration(
                requested_route.engine_id(),
                requested_route.backend_id(),
                requested_route.provider_id(),
                requested_route.configuration_id(),
                requested_route.target_id(),
                requested_route.device_id(),
                NumericDataType.from_identifier(execution.master_dtype()),
                NumericDataType.from_identifier(execution.compute_dtype()),
                NumericDataType.from_identifier(execution.accumulation_dtype()),
                NumericDataType.from_identifier(execution.storage_dtype()),
                execution.materialization_permission(),
            )
            route = MaxGpuForwardRoute.from_execution(configuration)
        except _:
            raise Error("invalid_mode_less_typed_route")
        assert_equal(max_gpu_forward_numeric_route_admitted(route), True)
        assert_equal(max_gpu_forward_target_route_admitted(route), True)
        # When: An unregistered route ID or widened accumulation is proposed.
        route.route._configuration_id += "_strict"
        assert_equal(max_gpu_forward_target_route_admitted(route), False)
        route.accumulation = "fp64"
        assert_equal(max_gpu_forward_numeric_route_admitted(route), False)
    # Then: The dtype checks remain prerequisites and nonfinite remains exit 3.
    assert_equal(MaxGpuExecutionError.non_finite.identifier(), "non_finite")
    assert_equal(ModelExecutionFailure.non_finite().exit_code(), 3)
    assert_equal(
        ModelExecutionFailure.non_finite().message(),
        "model_execution:non_finite",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
