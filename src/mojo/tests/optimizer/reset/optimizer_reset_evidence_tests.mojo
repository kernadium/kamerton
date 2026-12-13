"""BDD tests for private canonical reset evidence and retry authority."""

from std.collections import List
from std.testing import (
    assert_equal,
    TestSuite,
)
from kamerton_mojo.configuration import AuthenticatedInitializationInput
from kamerton_mojo.optimizer import (
    OptimizerResetMaterialRequest,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_evidence import (
    _complete_reset_evidence,
    _prepare_reset_evidence,
)
from kamerton_mojo.optimizer.reset.reset_event_types import (
    OptimizerResetEvidence,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.optimizer.state_support.state_payload_identity import (
    _hash,
)
from tests.optimizer.reset.optimizer_reset_state_support import (
    _CONFIGURATION_SHA256,
    _NEXT_GENERATION,
)
from tests.optimizer.reset.optimizer_reset_evidence_support import (
    _hybrid_reset_evidence_fixture,
)


def test_should_prepare_canonical_hybrid_reset_evidence_without_adoption_when_completing_private_reset_evidence() raises:
    # Given: Authenticated hybrid state, ledger, selection, and exact material.
    var fixture = _hybrid_reset_evidence_fixture()
    # When: The host optimizer prepares and completes canonical evidence only.
    var evidence: OptimizerResetEvidence
    var observed_material_request: OptimizerResetMaterialRequest
    try:
        observed_material_request = fixture.prepared.material_request()
        evidence = _complete_reset_evidence(fixture.prepared, _NEXT_GENERATION)
    except error:
        raise Error(
            "unexpected_reset_evidence_completion_refusal:" + error.identifier()
        )
    # Then: The request, ledger, and event bind the exact pre/post authorities.
    var observed_material_generation: UInt32
    var observed_ledger_generation: UInt32
    var observed_pre_generation: String
    var observed_post_generation: String
    var observed_slice_count: UInt64
    var observed_pre_ledger_sha256: String
    var observed_post_ledger_sha256: String
    var observed_ledger_sha256: String
    var observed_event_sha256: String
    var computed_ledger_sha256: String
    var computed_event_sha256: String
    var current_entry_count: UInt64
    var current_generation: String
    try:
        observed_material_generation = observed_material_request.selection_at(
            0
        ).neuron_reset_generation()
        var next_ledger = evidence.generation_ledger()
        observed_ledger_generation = next_ledger.entry_at(
            0
        ).neuron_reset_generation()
        ref artifacts = evidence.reset_artifacts()
        var event = artifacts.event()
        observed_pre_generation = event.pre_parameter_generation_id()
        observed_post_generation = event.post_parameter_generation_id()
        observed_slice_count = event.selected_slice_count()
        observed_pre_ledger_sha256 = event.pre_generation_ledger_sha256()
        observed_post_ledger_sha256 = event.post_generation_ledger_sha256()
        observed_ledger_sha256 = artifacts.generation_ledger_sha256()
        observed_event_sha256 = artifacts.event_sha256()
        var canonical_ledger = _encode_neuron_reset_ledger(
            fixture.model, next_ledger
        )
        computed_ledger_sha256 = _hash(canonical_ledger)
        computed_event_sha256 = _hash(artifacts.event_payload())
        current_entry_count = fixture.current.ledger_entry_count()
        current_generation = fixture.current.parameter_generation_id()
    except error:
        raise Error(
            "unexpected_reset_evidence_read_refusal:" + error.identifier()
        )
    assert_equal(observed_material_request.selection_count(), UInt64(1))
    assert_equal(observed_material_generation, UInt32(1))
    assert_equal(observed_ledger_generation, UInt32(1))
    assert_equal(observed_pre_generation, fixture.current_generation)
    assert_equal(observed_post_generation, _NEXT_GENERATION)
    assert_equal(observed_slice_count, UInt64(1))
    assert_equal(observed_pre_ledger_sha256, fixture.current_ledger_sha256)
    assert_equal(observed_post_ledger_sha256, observed_ledger_sha256)
    assert_equal(computed_ledger_sha256, observed_ledger_sha256)
    assert_equal(computed_event_sha256, observed_event_sha256)
    assert_equal(current_entry_count, UInt64(0))
    assert_equal(current_generation, fixture.current_generation)


def test_should_refuse_stale_or_unchanged_reset_evidence_and_allow_retry_when_receipts_do_not_advance_the_authenticated_snapshot() raises:
    # Given: One valid host reset candidate with no published owner mutation.
    var fixture = _hybrid_reset_evidence_fixture()
    # When: An unchanged receipt refuses, then the same private candidate retries.
    var unchanged = "not_refused"
    try:
        _ = _complete_reset_evidence(
            fixture.prepared, fixture.current_generation
        )
    except error:
        unchanged = error.identifier()
    var evidence: OptimizerResetEvidence
    var next_ledger: NeuronResetGenerationLedger
    var next_payload: List[UInt8]
    var next_ledger_sha256: String
    try:
        evidence = _complete_reset_evidence(fixture.prepared, _NEXT_GENERATION)
        next_ledger = evidence.generation_ledger()
        next_payload = evidence.reset_artifacts().generation_ledger_payload()
        next_ledger_sha256 = (
            evidence.reset_artifacts().generation_ledger_sha256()
        )
    except error:
        raise Error(
            "unexpected_reset_evidence_retry_refusal:" + error.identifier()
        )
    var replay = "not_refused"
    try:
        _ = _prepare_reset_evidence(
            fixture.configuration,
            fixture.model,
            AuthenticatedInitializationInput(0),
            _CONFIGURATION_SHA256,
            _NEXT_GENERATION,
            next_ledger,
            next_payload,
            next_ledger_sha256,
            fixture.request,
            fixture.material,
        )
    except error:
        replay = error.identifier()
    # Then: Stable refusals leave the old host snapshot intact and retryable.
    var current_entry_count = fixture.current.ledger_entry_count()
    var observed_current_generation = fixture.current.parameter_generation_id()
    assert_equal(unchanged, "parameter_generation_unchanged")
    assert_equal(replay, "invalid_reset_authority")
    assert_equal(current_entry_count, UInt64(0))
    assert_equal(observed_current_generation, fixture.current_generation)
    assert_equal(next_ledger_sha256 == fixture.current_ledger_sha256, False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
