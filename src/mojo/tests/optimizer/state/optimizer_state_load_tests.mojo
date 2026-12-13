"""BDD tests for complete authenticated optimizer-state loading."""

from std.collections import List
from std.testing import assert_equal, TestSuite
from kamerton_mojo.optimizer import (
    load_state,
    OptimizerMomentKind,
    OptimizerStateAndLedger,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
    _source_generation,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _VALID,
    _NONFINITE_FIRST_MOMENT,
    _NEGATIVE_SECOND_MOMENT,
    _NEGATIVE_ZERO_COHORT,
    _MISSING_MOMENT,
    _CONFIGURATION_SHA256,
    _INITIALIZATION_SHA256,
    _OTHER_SHA256,
    _hash,
    _fixture,
    _payloads,
    _refusal,
    _small_model,
    _ledger_entry,
    _moment_bits,
)


def test_should_publish_exact_nonaliasing_state_when_all_members_authenticate() raises:
    # Given: Exact AdamW32 state, ledger, descriptor, and one live generation.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var fixture = _fixture(model, "adamw32", _source_generation(source), _VALID)
    var payloads = _payloads(fixture)
    var descriptor_count = UInt64(len(fixture.descriptor_bytes))
    var descriptor_sha256 = fixture.descriptor_sha256
    # When: The adapter captures bytes before hostile caller buffers are changed.
    fixture.descriptor_bytes[0] = UInt8(ord("["))
    fixture.state_tensorpack_bytes[0] = UInt8(0)
    fixture.ledger_bytes[0] = UInt8(ord("["))
    var candidate: OptimizerStateAndLedger
    var execution = _execution("fp32")
    try:
        candidate = load_state(
            configuration,
            model,
            execution,
            _CONFIGURATION_SHA256,
            source,
            payloads,
            descriptor_count,
            descriptor_sha256,
        )
    except error:
        raise Error(
            "unexpected_optimizer_state_load_refusal:" + error.identifier()
        )
    # Then: Only the captured complete candidate is published with fresh views.
    assert_equal(candidate.optimizer_variant().identifier(), "adamw32")
    assert_equal(candidate.parameter_state_count(), UInt64(7))
    assert_equal(candidate.cohort_count(), UInt64(10))
    assert_equal(candidate.update_count(), UInt64(7))
    assert_equal(
        candidate.initialization_event_identity_sha256(),
        _INITIALIZATION_SHA256,
    )
    assert_equal(candidate.ledger_entry_count(), UInt64(1))
    var entry = _ledger_entry(candidate, 0)
    assert_equal(entry.block_number(), UInt64(0))
    assert_equal(entry.intermediate_index(), UInt64(2))
    assert_equal(entry.neuron_reset_generation(), UInt32(3))
    var first = _moment_bits(candidate, 0, OptimizerMomentKind.first)
    var second = _moment_bits(candidate, 0, OptimizerMomentKind.second)
    assert_equal(first[0], UInt32(0x3F000000))
    assert_equal(second[0], UInt32(0x3E800000))
    first[0] = 0
    assert_equal(
        _moment_bits(candidate, 0, OptimizerMomentKind.first)[0],
        UInt32(0x3F000000),
    )


def test_should_refuse_before_publication_when_member_authentication_fails() raises:
    # Given: Valid bindings plus adjacent descriptor, ledger, and state mutations.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var invalid_syntax = _fixture(
        model, "adamw32", _source_generation(source), _VALID
    )
    invalid_syntax.descriptor_bytes[0] = UInt8(ord("["))
    invalid_syntax.descriptor_sha256 = _hash(invalid_syntax.descriptor_bytes)
    var ledger_mismatch = _fixture(
        model, "adamw32", _source_generation(source), _VALID
    )
    ledger_mismatch.ledger_bytes[0] = UInt8(ord("["))
    var state_mismatch = _fixture(
        model, "adamw32", _source_generation(source), _VALID
    )
    state_mismatch.state_tensorpack_bytes[0] = UInt8(0)
    var valid = _fixture(model, "adamw32", _source_generation(source), _VALID)
    # When: Each mutation crosses the authenticated load boundary.
    var invalid_digest = _refusal(
        configuration,
        model,
        source,
        valid,
        UInt64(len(valid.descriptor_bytes)),
        "not-a-digest",
    )
    var descriptor_authentication = _refusal(
        configuration,
        model,
        source,
        valid,
        UInt64(len(valid.descriptor_bytes)),
        _OTHER_SHA256,
    )
    var descriptor_syntax = _refusal(
        configuration,
        model,
        source,
        invalid_syntax,
        UInt64(len(invalid_syntax.descriptor_bytes)),
        invalid_syntax.descriptor_sha256,
    )
    var ledger_authentication = _refusal(
        configuration,
        model,
        source,
        ledger_mismatch,
        UInt64(len(ledger_mismatch.descriptor_bytes)),
        ledger_mismatch.descriptor_sha256,
    )
    var state_authentication = _refusal(
        configuration,
        model,
        source,
        state_mismatch,
        UInt64(len(state_mismatch.descriptor_bytes)),
        state_mismatch.descriptor_sha256,
    )
    # Then: Every refusal is typed and no partial candidate escapes.
    assert_equal(invalid_digest, "invalid_descriptor_sha256")
    assert_equal(descriptor_authentication, "descriptor_authentication_failed")
    assert_equal(descriptor_syntax, "invalid_descriptor")
    assert_equal(
        ledger_authentication,
        "neuron_reset_ledger_authentication_failed",
    )
    assert_equal(state_authentication, "invalid_state_tensorpack")


def test_should_refuse_invalid_state_domain_and_inventory_without_publication_when_authenticating_state_semantics() raises:
    # Given: Reauthenticated packs with one nonfinite, domain, or inventory defect.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("adamw32")
    var generation = _source_generation(source)
    var nonfinite = _fixture(
        model, "adamw32", generation, _NONFINITE_FIRST_MOMENT
    )
    var negative_second = _fixture(
        model, "adamw32", generation, _NEGATIVE_SECOND_MOMENT
    )
    var negative_zero = _fixture(
        model, "adamw32", generation, _NEGATIVE_ZERO_COHORT
    )
    var missing = _fixture(model, "adamw32", generation, _MISSING_MOMENT)
    var wrong_generation = _fixture(model, "adamw32", _OTHER_SHA256, _VALID)
    # When: Each complete artifact reaches semantic state authentication.
    var nonfinite_error = _refusal(
        configuration,
        model,
        source,
        nonfinite,
        UInt64(len(nonfinite.descriptor_bytes)),
        nonfinite.descriptor_sha256,
    )
    var negative_error = _refusal(
        configuration,
        model,
        source,
        negative_second,
        UInt64(len(negative_second.descriptor_bytes)),
        negative_second.descriptor_sha256,
    )
    var age_error = _refusal(
        configuration,
        model,
        source,
        negative_zero,
        UInt64(len(negative_zero.descriptor_bytes)),
        negative_zero.descriptor_sha256,
    )
    var inventory_error = _refusal(
        configuration,
        model,
        source,
        missing,
        UInt64(len(missing.descriptor_bytes)),
        missing.descriptor_sha256,
    )
    var generation_error = _refusal(
        configuration,
        model,
        source,
        wrong_generation,
        UInt64(len(wrong_generation.descriptor_bytes)),
        wrong_generation.descriptor_sha256,
    )
    # Then: Numerical, structural, and live-authority failures remain distinct.
    assert_equal(nonfinite_error, "nonfinite_state_value")
    assert_equal(negative_error, "invalid_state_value")
    assert_equal(age_error, "invalid_state_value")
    assert_equal(inventory_error, "state_inventory_mismatch")
    assert_equal(generation_error, "parameter_generation_mismatch")


def test_should_admit_hybrid_small_matrix_fp32_storage_with_authenticated_envelope_when_matrices_are_below_q8_threshold() raises:
    # Given: A hybrid-tagged descriptor and authenticated live parameter generation.
    var model = _small_model()
    var source = _source(model)
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var fixture = _fixture(
        model,
        "hybrid_blockwise_adamw8bit",
        _source_generation(source),
        _VALID,
    )
    # When: Below-threshold matrices require the ordinary FP32 moment records.
    var observed = _refusal(
        configuration,
        model,
        source,
        fixture,
        UInt64(len(fixture.descriptor_bytes)),
        fixture.descriptor_sha256,
    )
    # Then: Hybrid's per-parameter storage selector admits those exact records.
    assert_equal(observed, "not_refused")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
