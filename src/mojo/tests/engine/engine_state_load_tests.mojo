"""BDD tests for authenticated atomic engine parameter-state loading."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine import (
    capture_parameters,
    load_state,
    EngineStateArtifact,
    EngineStateError,
    InitializedEngine,
)
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo import tensorpack
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _prediction_workload,
)
from tests.tensor_view_support import _contiguous, _data_type, _fp32_bits


from tests.engine.engine_state_load_support import (
    _state_model,
    _record,
    _state_records,
    _state_bytes,
    _hash,
    _artifact,
    _load,
    _load_refusal,
    _zeros,
    _artifact_with,
    _parameter_bits,
)


def test_should_adopt_generation_and_invalidate_retained_validity_when_complete_state_is_loaded() raises:
    # Given: Distinct same-shape generations and one retained validity token.
    var target = _initialize(_state_model(), 0)
    var source = _initialize(_state_model(), 1)
    var retained = target._parameter_registry._generation_validity
    var source_bytes = _state_bytes(source)
    var source_artifact = _artifact(
        source_bytes, source.parameter_generation_id()
    )
    var original_generation = target.parameter_generation_id()
    # When: The complete source checkpoint authenticates and is adopted.
    _load(target, source_bytes, source_artifact)
    # Then: Exact source values replace the registry and prior generation token is invalid.
    assert_equal(
        target.parameter_generation_id(), source.parameter_generation_id()
    )
    assert_equal(target.parameter_generation_id() != original_generation, True)
    assert_equal(target.parameter_count(), source.parameter_count())
    for parameter_index in range(Int(source.parameter_count())):
        var logical_index = UInt64(parameter_index)
        assert_equal(
            _parameter_bits(target, logical_index),
            _parameter_bits(source, logical_index),
        )
    assert_equal(retained.is_current(), False)
    assert_equal(
        target._parameter_registry._generation_validity.is_current(), True
    )
    var target_runtime = _cpu_engine[DType.float32](
        target, _prediction_workload()
    )
    var source_runtime = _cpu_engine[DType.float32](
        source, _prediction_workload()
    )
    var target_forward = target_runtime.execute_forward(
        [Float32(2.0)], "batch-load", ModelLossInput.none()
    )
    var source_forward = source_runtime.execute_forward(
        [Float32(2.0)], "batch-load", ModelLossInput.none()
    )
    assert_equal(target_forward.output_bits, source_forward.output_bits)


def test_should_invalidate_retained_validity_when_generation_is_unchanged() raises:
    # Given: One engine, its own canonical bytes, and a retained generation token.
    var engine = _initialize(_state_model(), 0)
    var bytes = _state_bytes(engine)
    var artifact = _artifact(bytes, engine.parameter_generation_id())
    var retained = engine._parameter_registry._generation_validity
    # When: The same generation authenticates as a new adoption event.
    _load(engine, bytes, artifact)
    # Then: Event success invalidates the prior registry token unconditionally.
    assert_equal(retained.is_current(), False)
    assert_equal(
        engine._parameter_registry._generation_validity.is_current(), True
    )
    assert_equal(
        engine.parameter_generation_id(), artifact.parameter_generation_id()
    )


def test_should_preserve_live_engine_when_ordered_authentication_refuses() raises:
    # Given: One initialized owner plus wrong extent, digest, generation, and inventory candidates.
    var engine = _initialize(_state_model(), 0)
    var source = _initialize(_state_model(), 1)
    var retained = engine._parameter_registry._generation_validity
    var initial_generation = engine.parameter_generation_id()
    var bytes = _state_bytes(source)
    var valid_artifact = _artifact(bytes, source.parameter_generation_id())
    var extent_artifact = _artifact_with(
        UInt64(len(bytes) + 1),
        _zeros(64),
        source.parameter_generation_id(),
    )
    var corrupted = bytes.copy()
    corrupted[len(corrupted) - 1] ^= UInt8(1)
    var generation_artifact = _artifact(bytes, initial_generation)
    var wrong_dtype_bytes = _state_bytes(source, wrong_first_data_type=True)
    var wrong_dtype_artifact = _artifact(
        wrong_dtype_bytes, source.parameter_generation_id()
    )
    var nonfinite_bytes = _state_bytes(source, nonfinite_first_value=True)
    var nonfinite_artifact = _artifact(
        nonfinite_bytes, source.parameter_generation_id()
    )
    var extra_bytes = _state_bytes(source, extra_record=True)
    var extra_artifact = _artifact(
        extra_bytes, source.parameter_generation_id()
    )
    # When: Each boundary rejects in order.
    var extent_refusal = _load_refusal(engine, bytes, extent_artifact)
    var digest_refusal = _load_refusal(engine, corrupted, valid_artifact)
    var generation_refusal = _load_refusal(engine, bytes, generation_artifact)
    var dtype_refusal = _load_refusal(
        engine, wrong_dtype_bytes, wrong_dtype_artifact
    )
    var finite_refusal = _load_refusal(
        engine, nonfinite_bytes, nonfinite_artifact
    )
    var extra_refusal = _load_refusal(engine, extra_bytes, extra_artifact)
    # Then: Refusal identities preserve registry and current generation validity.
    assert_equal(
        extent_refusal, EngineStateError.state_byte_count_mismatch.identifier()
    )
    assert_equal(digest_refusal, "complete_file_sha256_mismatch")
    assert_equal(
        generation_refusal,
        EngineStateError.parameter_fingerprint_mismatch.identifier(),
    )
    assert_equal(
        dtype_refusal,
        EngineStateError.parameter_inventory_mismatch.identifier(),
    )
    assert_equal(
        finite_refusal,
        EngineStateError.non_finite.identifier(),
    )
    assert_equal(extra_refusal, "tensor_count_resource_budget_exceeded")
    assert_equal(engine.parameter_generation_id(), initial_generation)
    assert_equal(retained.is_current(), True)


def test_should_refuse_before_loading_when_artifact_identity_is_noncanonical() raises:
    # Given: Correct-length uppercase digest and generation spellings.
    var uppercase = String()
    for _ in range(64):
        uppercase += "A"
    var generation = _zeros(64)
    # When: Neither noncanonical identity can enter an engine-state artifact.
    var digest_refusal = String("not_refused")
    try:
        _ = EngineStateArtifact(0, uppercase, generation, generation)
    except error:
        digest_refusal = error.identifier()
    var generation_refusal = String("not_refused")
    try:
        _ = EngineStateArtifact(0, generation, uppercase, generation)
    except error:
        generation_refusal = error.identifier()
    # Then: Artifact construction is closed before state bytes are considered.
    assert_equal(
        digest_refusal, EngineStateError.invalid_state_artifact.identifier()
    )
    assert_equal(
        generation_refusal, EngineStateError.invalid_state_artifact.identifier()
    )


def test_should_preserve_saved_freshness_when_parameter_bytes_are_unchanged() raises:
    # Given: Authenticated native state metadata has later freshness and the initial byte fingerprint.
    var engine = _initialize(_state_model(), 0)
    var source = _initialize(_state_model(), 1)
    var bytes = _state_bytes(source)
    var fingerprint = source.parameter_fingerprint_sha256()
    var generation = _zeros(64)
    assert_equal(generation == fingerprint, False)
    var artifact: EngineStateArtifact
    var corrupted_fingerprint: EngineStateArtifact
    var digest = _hash(bytes)
    try:
        artifact = EngineStateArtifact(
            UInt64(len(bytes)), digest, generation, fingerprint
        )
        corrupted_fingerprint = EngineStateArtifact(
            UInt64(len(bytes)), digest, generation, generation
        )
    except error:
        raise Error("unexpected_state_artifact_refusal:" + error.identifier())
    # When: A false independent fingerprint refuses, then the genuine complete binding loads.
    var before = engine.parameter_generation_id()
    assert_equal(
        _load_refusal(engine, bytes, corrupted_fingerprint),
        "parameter_fingerprint_mismatch",
    )
    assert_equal(engine.parameter_generation_id(), before)
    _load(engine, bytes, artifact)
    # Then: Byte identity stays independently recomputed; saved freshness is never re-fingerprinted.
    assert_equal(engine.parameter_generation_id(), generation)
    assert_equal(engine.parameter_fingerprint_sha256(), fingerprint)
    assert_equal(_state_bytes(engine), bytes)


def test_should_capture_only_authenticated_parameters_when_graph_owner_has_no_seed() raises:
    # Given: Explicit current model and bare authenticated parameter bytes, with no initialization lineage.
    var model = _state_model()
    var source = _initialize(model, 7)
    var bytes = _state_bytes(source)
    var digest: String
    try:
        digest = tensorpack.hash_tensor_pack(bytes)
    except _:
        raise Error("unexpected_capture_hash_refusal")
    var captured: InitializedEngine
    # When: The existing inventory decoder captures actual bytes without initializing any parameter.
    try:
        captured = capture_parameters(model, bytes, UInt64(len(bytes)), digest)
    except error:
        raise Error("unexpected_graph_capture_refusal:" + error.identifier())
    # Then: The byte-fingerprint graph convention is explicit, and no seed or backward authority is invented.
    assert_equal(
        captured.parameter_generation_id(),
        source.parameter_fingerprint_sha256(),
    )
    assert_equal(
        captured.parameter_fingerprint_sha256(),
        source.parameter_fingerprint_sha256(),
    )
    assert_equal(captured.has_initialization_input(), False)
    var seed_refused = False
    try:
        _ = captured.parameter_seed()
    except _:
        seed_refused = True
    assert_equal(seed_refused, True)
    var source_runtime = _cpu_engine[DType.float32](
        source, _prediction_workload()
    )
    var captured_runtime = _cpu_engine[DType.float32](
        captured, _prediction_workload()
    )
    var expected = source_runtime.execute_forward(
        [Float32(2.0)], "captured-batch", ModelLossInput.none()
    )
    var actual = captured_runtime.execute_forward(
        [Float32(2.0)], "captured-batch", ModelLossInput.none()
    )
    assert_equal(actual.output_bits, expected.output_bits)


def test_should_invalidate_retained_snapshot_when_authenticated_bytes_reuse_generation() raises:
    # Given: Distinct authenticated states and a retained read-only generation token.
    var source = _initialize(_state_model(), 0)
    var replacement = _initialize(_state_model(), 1)
    var retained = source._parameter_registry._generation_validity
    var generation = source.parameter_generation_id()
    var bytes = _state_bytes(replacement)
    var digest = _hash(bytes)
    var artifact: EngineStateArtifact
    try:
        artifact = EngineStateArtifact(
            UInt64(len(bytes)),
            digest,
            generation,
            replacement.parameter_fingerprint_sha256(),
        )
    except error:
        raise Error("replacement_state_fixture_refused:" + error.identifier())
    # When: The public state API atomically adopts changed bytes with the old ID.
    _load(source, bytes, artifact)
    # Then: Generation equality cannot keep the old immutable snapshot current.
    assert_equal(source.parameter_generation_id(), generation)
    assert_equal(retained.is_current(), False)
    assert_equal(
        source._parameter_registry._generation_validity.is_current(), True
    )
    assert_equal(
        source.parameter_fingerprint_sha256(),
        replacement.parameter_fingerprint_sha256(),
    )


def test_should_preserve_retained_snapshot_when_public_source_mutation_is_refused() raises:
    # Given: A retained generation and the public parameter accessor's owned copy.
    var source = _initialize(_state_model(), 0)
    var retained = source._parameter_registry._generation_validity
    var original = _parameter_bits(source, 0)
    var copy = _parameter_bits(source, 0)
    copy[0] = copy[0] ^ UInt64(1)
    var bytes = _state_bytes(source)
    var artifact = _artifact(bytes, source.parameter_generation_id())
    bytes[0] = bytes[0] ^ UInt8(1)
    # When: An external copy is changed and a corrupt public load is attempted.
    assert_equal(_load_refusal(source, bytes, artifact) != "not_refused", True)
    # Then: Neither route writes in-place into source storage or invalidates it.
    assert_equal(_parameter_bits(source, 0), original)
    assert_equal(retained.is_current(), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
