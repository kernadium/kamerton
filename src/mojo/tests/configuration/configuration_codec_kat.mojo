"""Consuming-binary BDD KATs for the Mojo configuration codec."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration.admission import (
    _configuration_sha256,
    parse_configuration,
    validate_configuration,
)
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.configuration.canonical_json import _CanonicalJsonCursor
from kamerton_mojo.configuration.identities import (
    LossIdentity,
    NumericDataType,
    OptimizerVariant,
)
from kamerton_mojo.configuration.aggregate_records import (
    ConfigurationRecord,
)
from kamerton_mojo.configuration.execution_records import (
    ExecutionConfiguration,
)
from kamerton_mojo.configuration.records import (
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import (
    _format_configuration_number,
    serialize_configuration,
)


from tests.byte_support import _bytes
from tests.configuration.configuration_codec_support import (
    _assert_format,
    _assert_nonfinite_refusal,
    _midpoint_configuration,
    _retained_training_configuration,
)
from tests.configuration.json_number_cases import _number_cases, _NumberFailures
from tests.configuration.protected_formatter_rows import (
    _protected_formatter_rows,
)


def test_should_keep_canonical_admission_when_regression_numbers_are_read() raises:
    # Given: The same independent bits with reference canonical/integer outcomes.
    var rows = _number_cases()
    var failures = _NumberFailures(len(rows))
    for row in rows:
        print("configuration_number:" + row.row_id)
        var cursor = _CanonicalJsonCursor(_bytes(row.token))
        var observed = Float64(0)
        var refusal = String()
        # When: The configuration reader applies its unchanged stricter policy.
        try:
            observed = cursor.finite_number()
        except error:
            refusal = error.identifier()
        # Then: Acceptance and refused class agree, with exact bits when admitted.
        var expected = "refusal=" + row.configuration_error
        var actual = "refusal=" + refusal
        var holds = refusal == row.configuration_error
        if row.configuration_error == "":
            expected += "; finished=true; bits=" + String(row.bits)
        if refusal == "":
            holds = (
                holds
                and cursor.finished()
                and bitcast[DType.uint64](observed) == row.bits
            )
            actual += (
                "; finished="
                + ("true" if cursor.finished() else "false")
                + "; bits="
                + String(bitcast[DType.uint64](observed))
            )
        failures.record(
            "configuration:" + row.row_id + " token=" + row.token,
            holds,
            expected,
            actual,
        )
    failures.finish()


def test_should_match_protected_formatter_rows_when_codec_is_consumed() raises:
    # Given: The 25 exact formatter rows of the protected ARCH-001 asset.
    var rows = _protected_formatter_rows()
    # When: Config's canonical-number route calls the selected static shim.
    for row in rows:
        _assert_format(row.row_id, row.binary64_bits, row.expected)
    # Then: Every row reports its exact protected spelling.
    assert_equal(len(rows), 25)


def test_should_refuse_protected_nonfinite_rows_when_codec_is_consumed() raises:
    # Given: Both protected nonfinite binary64 rows.
    # When: Config's canonical-number route reaches the selected static shim.
    _assert_nonfinite_refusal("rfc8785_nan_refusal", 0x7FFFFFFFFFFFFFFF)
    _assert_nonfinite_refusal(
        "rfc8785_positive_infinity_refusal", 0x7FF0000000000000
    )
    # Then: Neither value acquires JSON bytes.


def test_should_preserve_midpoint_when_typed_configuration_round_trips() raises:
    # Given: A valid record containing the exact protected midpoint binary64 value.
    var admitted: ConfigurationRecord
    var second: List[UInt8]
    var expected: List[UInt8]
    var formatted_midpoint: String
    # When: Serialize, parse, validate, and serialize execute through one codec.
    try:
        var configuration = _midpoint_configuration()
        var first = serialize_configuration(configuration)
        var digest = _configuration_sha256(first)
        var parsed = parse_configuration(first, UInt64(len(first)), digest)
        first[0] = UInt8(ord("["))
        admitted = validate_configuration(parsed)
        second = serialize_configuration(admitted)
        expected = serialize_configuration(_midpoint_configuration())
        formatted_midpoint = _format_configuration_number(
            admitted.model_configuration().rms_epsilon()
        )
    except error:
        raise Error("unexpected_midpoint_refusal:" + error.identifier())
    # Then: Snapshot ownership, exact bits, and exact canonical bytes survive.
    assert_equal(
        bitcast[DType.uint64](admitted.model_configuration().rms_epsilon()),
        UInt64(0x42D75AFE235124E8),
    )
    assert_equal(formatted_midpoint, "102718312891539.62")
    assert_equal(second, expected)
    print(
        "typed_configuration_round_trip:typed_configuration_midpoint_serialize_parse_validate_round_trip"
    )


def test_should_match_retained_identity_when_training_branch_round_trips() raises:
    # Given: The existing cross-language canonical training configuration.
    var original: List[UInt8]
    var repeated: List[UInt8]
    var digest: String
    # When: The optimizer-bearing branch serializes, parses, and validates.
    try:
        original = serialize_configuration(_retained_training_configuration())
        digest = _configuration_sha256(original)
        var parsed = parse_configuration(
            original, UInt64(len(original)), digest
        )
        var admitted = validate_configuration(parsed)
        repeated = serialize_configuration(admitted)
    except error:
        raise Error(
            "unexpected_training_configuration_refusal:" + error.identifier()
        )
    # Then: The configuration round-trips with the expected byte length and digest.
    assert_equal(len(original), 834)
    assert_equal(
        digest,
        "2a57f098542976304cef4febc2c941bb74475be48126605f6f49007622ea95e5",
    )
    assert_equal(repeated, original)


def test_should_match_retained_identity_when_no_batch_configuration_round_trips() raises:
    # Given: The current independent model-only configuration has two explicit nulls.
    var original: List[UInt8]
    var repeated: List[UInt8]
    var digest: String
    var has_workload: Bool
    var has_optimizer: Bool
    try:
        var configuration = _retained_training_configuration()
        configuration._workload = Optional[WorkloadConfiguration]()
        configuration._optimizer = Optional[OptimizerConfiguration]()
        original = serialize_configuration(configuration)
        digest = _configuration_sha256(original)
        # When: The authenticated codec materializes and reserializes the null sections.
        var parsed = parse_configuration(
            original, UInt64(len(original)), digest
        )
        var admitted = validate_configuration(parsed)
        has_workload = admitted.has_workload_configuration()
        has_optimizer = admitted.has_optimizer_configuration()
        repeated = serialize_configuration(admitted)
    except error:
        raise Error("unexpected_no_batch_codec_refusal:" + error.identifier())
    # Then: Decoding and re-encoding preserves the absence of workload and optimizer settings.
    assert_equal(has_workload, False)
    assert_equal(has_optimizer, False)
    assert_equal(len(original), 562)
    assert_equal(
        digest,
        "760e4aa329c0ac1bbb89d3cdb5a3faa2b4a1490a7cb32ca4bfeff7ac153733f6",
    )
    assert_equal(repeated, original)


def test_should_refuse_forged_records_when_serializer_reauthenticates() raises:
    # Given: Caller-mutated record fields outside both constructor domains.
    var candidates = List[ConfigurationRecord]()
    try:
        var invalid_model = _retained_training_configuration()
        invalid_model._model._input_width = -1
        candidates.append(invalid_model^)
        var valid = _retained_training_configuration()
        var optimizer = valid.optimizer_configuration()
        optimizer._beta_one = 2.0
        var execution = valid.execution_configuration()
        candidates.append(
            ConfigurationRecord(
                valid.contract_id(),
                valid.model_configuration(),
                valid.workload_configuration(),
                optimizer,
                execution^,
            )
        )
        var invalid_identity = _retained_training_configuration()
        var workload = invalid_identity.workload_configuration()
        var loss = workload.loss_identity()
        loss._code = 2
        workload._loss_identity = loss
        invalid_identity._workload = workload
        candidates.append(invalid_identity^)
    except error:
        raise Error("unexpected_forged_fixture_failure:" + error.identifier())
    # When: The public serializer reauthenticates each complete typed record.
    var refusal_count = 0
    var expected_classes: List[String] = ["semantic", "semantic", "syntax"]
    for candidate_index in range(len(candidates)):
        try:
            _ = serialize_configuration(candidates[candidate_index])
        except error:
            refusal_count += 1
            assert_equal(error.identifier(), expected_classes[candidate_index])
    # Then: No forged record can publish canonical bytes.
    assert_equal(refusal_count, 3)


def test_should_apply_utf16_order_when_generic_configuration_is_parsed() raises:
    # Given: Two authenticated objects differing only in non-BMP/BMP member order.
    var accepted = _bytes(
        '{"contract_id":"kamerton:configuration:1.0","𐀀":null,"":null}'
    )
    var refused = _bytes(
        '{"contract_id":"kamerton:configuration:1.0","":null,"𐀀":null}'
    )
    # When: Generic canonical parsing compares decoded names as UTF-16 units.
    try:
        var accepted_digest = _configuration_sha256(accepted)
        _ = parse_configuration(
            accepted, UInt64(len(accepted)), accepted_digest
        )
    except error:
        raise Error("unexpected_utf16_accept_refusal:" + error.identifier())
    var refused_count = 0
    try:
        var refused_digest = _configuration_sha256(refused)
        _ = parse_configuration(refused, UInt64(len(refused)), refused_digest)
    except error:
        refused_count += 1
        assert_equal(error.identifier(), ConfigurationError.syntax.identifier())
    # Then: Only RFC 8785 order is accepted and both protected rows are observed.
    assert_equal(refused_count, 1)
    print("utf16_order:utf16_non_bmp_before_bmp_accept")
    print("utf16_order:utf16_scalar_value_order_refusal")


def test_should_preserve_refusal_boundary_when_admission_phase_fails() raises:
    # Given: Valid JSON whose outer identity or closed semantic value is false.
    var semantic = _bytes(
        '{"contract_id":"kamerton:configuration:1.0",'
        + '"execution_configuration":{"accumulation_dtype":"fp32",'
        + '"backend_id":"host","compute_dtype":"fp32",'
        + '"configuration_id":"fp32","device_id":"cpu_0",'
        + '"engine_id":"mojo_cpu",'
        + '"master_dtype":"fp32","materialization_permission":"deny",'
        + '"provider_id":"mojo","storage_dtype":"fp32",'
        + '"target_id":"x86_64"},"model_configuration":{'
        + '"block_count":1,"input_width":1,"intermediate_width":1,'
        + '"model_width":1,'
        + '"output_bias":false,"output_width":1,'
        + '"rms_epsilon":1},"optimizer_configuration":null,'
        + '"workload_configuration":{"batch_size":0,'
        + '"loss_identity":"mean_squared_error"}}'
    )
    # When: Authentication precedes parsing and semantic construction is deferred.
    var authentication_count = 0
    try:
        var digest = _configuration_sha256(semantic)
        _ = parse_configuration(semantic, UInt64(len(semantic)) + 1, digest)
    except error:
        authentication_count += 1
        assert_equal(
            error.identifier(), ConfigurationError.authentication.identifier()
        )
    var semantic_count = 0
    try:
        var digest = _configuration_sha256(semantic)
        var parsed = parse_configuration(
            semantic, UInt64(len(semantic)), digest
        )
        _ = validate_configuration(parsed)
    except error:
        semantic_count += 1
        assert_equal(
            error.identifier(), ConfigurationError.semantic.identifier()
        )
    # Then: Each refusal comes from its owning phase without partial publication.
    assert_equal(authentication_count, 1)
    assert_equal(semantic_count, 1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
