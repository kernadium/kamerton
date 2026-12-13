"""OPT-STATE-001 persisted compatibility and source-provenance boundary tests."""

from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    OptimizerConfiguration,
    OptimizerVariant,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration.validation import (
    _validate_configuration_records,
)
from kamerton_mojo.optimizer import (
    dump_state,
    load_state,
    OptimizerStateAndLedger,
)
from kamerton_mojo.optimizer.state_support.state_compatibility import (
    _OptimizerStateCompatibility,
    _compatibility_sha256,
    _encode_compatibility,
)
from kamerton_mojo.optimizer.state_support.state_descriptor_admission import (
    _decode_descriptor,
)
from tests.dtype_conversion.dtype_conversion_support import (
    _execution,
    _numeric_data_type,
)
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _compatibility_bytes,
    _CONFIGURATION_SHA256,
    _Fixture,
    _fixture,
    _hash,
    _payloads,
    _small_model,
)
from tests.byte_support import _bytes


def _optimizer(
    variant: String = "adamw32",
    beta_one: Float64 = 0.9,
    beta_two: Float64 = 0.95,
) raises -> OptimizerConfiguration:
    try:
        return OptimizerConfiguration(
            OptimizerVariant.from_identifier(variant),
            0.2,
            beta_one,
            beta_two,
            0.0001,
            0.3,
        )
    except error:
        raise Error("unexpected_compatibility_optimizer:" + error.identifier())


def _configuration_identity(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
) raises -> String:
    var bytes: List[UInt8]
    try:
        var configuration = _validate_configuration_records(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            Optional[OptimizerConfiguration](optimizer),
            execution.copy(),
        )
        bytes = serialize_configuration(configuration)
    except error:
        raise Error(
            "unexpected_compatibility_configuration:" + error.identifier()
        )
    return _hash(bytes)


def _load_fixture(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
    configuration_sha256: String,
    source: _EngineParameterSource,
    fixture: _Fixture,
) raises -> OptimizerStateAndLedger:
    var payloads = _payloads(fixture)
    try:
        return load_state(
            optimizer,
            model,
            execution,
            configuration_sha256,
            source,
            payloads,
            UInt64(len(fixture.descriptor_bytes)),
            fixture.descriptor_sha256,
        )
    except error:
        raise Error("unexpected_compatible_load:" + error.identifier())


def _load_refusal(
    model: ModelConfiguration,
    optimizer: OptimizerConfiguration,
    execution: ExecutionConfiguration,
    source: _EngineParameterSource,
    fixture: _Fixture,
) raises -> String:
    var payloads = _payloads(fixture)
    try:
        _ = load_state(
            optimizer,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            UInt64(len(fixture.descriptor_bytes)),
            fixture.descriptor_sha256,
        )
    except error:
        return error.identifier()
    return "not_refused"


def _replace_descriptor(
    mut fixture: _Fixture, before: String, after: String
) raises:
    var text = String(from_utf8=fixture.descriptor_bytes)
    assert_equal(text == text.replace(before, after), False)
    fixture.descriptor_bytes = _bytes(text.replace(before, after))
    fixture.descriptor_sha256 = _hash(fixture.descriptor_bytes)


def _replace_projection(
    mut fixture: _Fixture,
    before: String,
    after: String,
    authenticate_projection: Bool,
) raises:
    var original = _compatibility_bytes("adamw32")
    var next = _bytes(String(from_utf8=original).replace(before, after))
    _replace_descriptor(
        fixture, String(from_utf8=original), String(from_utf8=next)
    )
    if authenticate_projection:
        _replace_descriptor(fixture, _hash(original), _hash(next))


def test_should_preserve_authenticated_source_when_compatible_target_changes() raises:
    # Given: Real distinct producing/target configuration digests with one compatible projection.
    var model = _small_model()
    var source = _source(model)
    var initial = _optimizer_configuration("adamw32")
    var target = _optimizer()
    var fp32 = _execution("fp32")
    var bf16 = _execution("bf16")
    var source_identity = _configuration_identity(model, initial, fp32)
    var target_identity = _configuration_identity(model, target, bf16)
    assert_equal(source_identity == target_identity, False)
    var fixture = _fixture(model, "adamw32", _source_generation(source))
    _replace_descriptor(fixture, _CONFIGURATION_SHA256, source_identity)
    # When: Load admits changed learning rate, decay, epsilon and compute/storage dtype, then re-dumps.
    var candidate = _load_fixture(
        model, target, bf16, target_identity, source, fixture
    )
    var descriptor: List[UInt8]
    var state: List[UInt8]
    var ledger: List[UInt8]
    var observed_source: String
    try:
        observed_source = candidate.source_configuration_sha256()
        var dumped = dump_state(
            target, model, bf16, target_identity, source, candidate
        )
        descriptor = dumped.descriptor_bytes()
        state = dumped.state_tensorpack_bytes()
        ledger = dumped.neuron_reset_generation_ledger_bytes()
    except error:
        raise Error("unexpected_compatible_dump:" + error.identifier())
    # Then: Provenance and all saved bytes remain exact; target digest is never substituted.
    assert_equal(observed_source, source_identity)
    assert_equal(descriptor, fixture.descriptor_bytes)
    assert_equal(state, fixture.state_tensorpack_bytes)
    assert_equal(ledger, fixture.ledger_bytes)
    assert_equal(candidate.update_count(), UInt64(7))
    assert_equal(
        candidate.parameter_generation_id(), _source_generation(source)
    )


def test_should_name_first_difference_before_inventory_when_compatibility_fields_conflict() raises:
    # Given: An authenticated descriptor plus targets differing in several ordered fields.
    var model = _small_model()
    var source = _source(model)
    var original_generation = _source_generation(source)
    var fixture = _fixture(model, "adamw32", _source_generation(source))
    var execution = _execution("fp32")
    var other_model = _model(output_bias=False, output_width=2)
    var other_variant = _optimizer("hybrid_blockwise_adamw8bit", 0.5, 0.75)
    var both_betas = _optimizer("adamw32", 0.5, 0.75)
    var beta_two = _optimizer("adamw32", 0.9, 0.75)
    # When: Each incompatible target reaches admission with the original, now mismatching, source plan.
    var model_error = _load_refusal(
        other_model, other_variant, execution, source, fixture
    )
    var variant_error = _load_refusal(
        model, other_variant, execution, source, fixture
    )
    var first_beta_error = _load_refusal(
        model, both_betas, execution, source, fixture
    )
    var second_beta_error = _load_refusal(
        model, beta_two, execution, source, fixture
    )
    # Then: Closed comparison order wins over later inventory/capability errors and leaves the source untouched.
    assert_equal(model_error, "incompatible_optimizer_state:model_sha256")
    assert_equal(
        variant_error, "incompatible_optimizer_state:optimizer_variant"
    )
    assert_equal(first_beta_error, "incompatible_optimizer_state:beta_one")
    assert_equal(second_beta_error, "incompatible_optimizer_state:beta_two")
    assert_equal(_source_generation(source), original_generation)


def test_should_reject_before_live_comparison_when_internal_projection_is_defective() raises:
    # Given: Reauthenticated descriptors with malformed/internal mismatches and an incompatible target.
    var model = _small_model()
    var source = _source(model)
    var execution = _execution("fp32")
    var target = _optimizer("adamw32", 0.5, 0.75)
    var digest = _fixture(model, "adamw32", _source_generation(source))
    var codec = _fixture(model, "adamw32", _source_generation(source))
    var number = _fixture(model, "adamw32", _source_generation(source))
    var outer = _fixture(model, "adamw32", _source_generation(source))
    _replace_projection(digest, "0.8999999761581421", "0.5", False)
    _replace_projection(
        codec,
        "fp32_moment_tensors_v1",
        "dynamic_blockwise_q8_moment_tensors_v1",
        True,
    )
    _replace_projection(number, "0.8999999761581421", "0.9", True)
    _replace_descriptor(
        outer,
        '"optimizer_variant":"adamw32","parameter_generation_id"',
        '"optimizer_variant":"hybrid_blockwise_adamw8bit","parameter_generation_id"',
    )
    # When: Exact outer hashes authenticate, but the nested record must still be authenticated independently.
    var digest_error = _load_refusal(model, target, execution, source, digest)
    var codec_error = _load_refusal(model, target, execution, source, codec)
    var number_error = _load_refusal(model, target, execution, source, number)
    var outer_error = _load_refusal(model, target, execution, source, outer)
    # Then: Persisted-state corruption never degrades into a usage/configuration mismatch.
    assert_equal(digest_error, "descriptor_authentication_failed")
    assert_equal(codec_error, "invalid_descriptor")
    assert_equal(number_error, "invalid_descriptor")
    assert_equal(outer_error, "invalid_descriptor")


def test_should_refuse_when_master_is_unadmitted_or_loaded_projection_drifts() raises:
    # Given: A valid saved state and explicit execution/master or post-load beta changes.
    var model = _small_model()
    var source = _source(model)
    var optimizer = _optimizer_configuration("adamw32")
    var execution = _execution("fp32")
    var invalid_execution = _execution("bf16")
    invalid_execution._master_data_type = _numeric_data_type("bf16")
    var fixture = _fixture(model, "adamw32", _source_generation(source))
    var candidate = _load_fixture(
        model, optimizer, execution, _CONFIGURATION_SHA256, source, fixture
    )
    var changed_beta = _optimizer("adamw32", 0.5)
    # When: Load consumes the actual master dtype and dump rechecks its retained compatibility authority.
    var master_error = _load_refusal(
        model, optimizer, invalid_execution, source, fixture
    )
    var drift_error = String("not_refused")
    try:
        _ = dump_state(
            changed_beta,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            candidate,
        )
    except error:
        drift_error = error.identifier()
    # Then: Neither a fixed fp32 fallback nor restamping an incompatible imported state is possible.
    assert_equal(master_error, "configuration")
    assert_equal(drift_error, "incompatible_optimizer_state:beta_one")
    assert_equal(candidate.update_count(), UInt64(7))


def test_should_match_known_answers_when_optimizer_state_descriptor_and_projection_are_maximal() raises:
    # Given: The approved maximal materialized binary32 beta and closed hybrid projection.
    var digest = (
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
    )
    var beta = bitcast[DType.float32](UInt32(0x35863973))
    var projection = _OptimizerStateCompatibility(
        digest, "hybrid_blockwise_adamw8bit", "fp32", beta, beta
    )
    var encoded: List[UInt8]
    var projection_sha256: String
    try:
        encoded = _encode_compatibility(projection)
        projection_sha256 = _compatibility_sha256(projection)
    except error:
        raise Error("unexpected_maximal_projection:" + error.identifier())
    var descriptor = _bytes(
        '{"configuration_sha256":"'
        + digest
        + '","contract_id":"kamerton:optimizer_state:1.0","neuron_reset_generation_ledger":{"byte_count":"18446744073709551615","sha256":"'
        + digest
        + '"},"optimizer_state_compatibility":'
        + String(from_utf8=encoded)
        + ',"optimizer_state_compatibility_sha256":"'
        + projection_sha256
        + '","optimizer_variant":"hybrid_blockwise_adamw8bit","parameter_generation_id":"'
        + digest
        + '","state_tensorpack":{"byte_count":"18446744073709551615","sha256":"'
        + digest
        + '"}}'
    )
    var descriptor_sha256 = _hash(descriptor)
    # When: The existing bounded decoder authenticates all 1404 current-label bytes.
    try:
        _ = _decode_descriptor(
            descriptor, UInt64(len(descriptor)), descriptor_sha256
        )
    except error:
        raise Error("unexpected_maximal_descriptor:" + error.identifier())
    # Then: Both independent normative KAT identities and exact physical limits match.
    assert_equal(len(encoded), 707)
    assert_equal(
        projection_sha256,
        "4a92c111b88598da2c096137ad10c8c3ab8abf8583c33b1d57f69c759b35aa3a",
    )
    assert_equal(len(descriptor), 1404)
    assert_equal(
        descriptor_sha256,
        "be18a6e3aa8343191a2059bc4a3b617d2bf01b25b4ae211e70372c48c926c28d",
    )
    # The adjacent byte count must fail at the extent guard, before JSON parsing.
    descriptor.append(UInt8(ord(" ")))
    assert_equal(len(descriptor), 1405)
    var oversized_sha256 = _hash(descriptor)
    var oversized_error = String("not_refused")
    try:
        _ = _decode_descriptor(
            descriptor, UInt64(len(descriptor)), oversized_sha256
        )
    except error:
        oversized_error = error.identifier()
    assert_equal(oversized_error, "payload_extent_out_of_bounds")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
