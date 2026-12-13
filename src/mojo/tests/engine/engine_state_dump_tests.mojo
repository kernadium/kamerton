"""BDD tests for canonical read-only engine parameter-state projection."""

from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine import (
    dump_state,
    EngineStateArtifact,
    EngineStateDump,
    InitializedEngine,
)
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from tests.engine.engine_state_load_support import (
    _hash,
    _load,
    _state_bytes,
    _state_model,
)
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _workload,
)


def _dump(engine: InitializedEngine) raises -> EngineStateDump:
    try:
        return dump_state(engine)
    except error:
        raise Error("unexpected_state_dump_refusal:" + error.identifier())


def _dump_artifact(dump: EngineStateDump) raises -> EngineStateArtifact:
    try:
        return dump.artifact()
    except error:
        raise Error("unexpected_dump_artifact_refusal:" + error.identifier())


def test_should_dump_exact_bytes_when_state_is_unchanged() raises:
    # Given: One initialized generation, its independent canonical fixture, and a bound engine.
    var engine = _initialize(_state_model(), 1)
    var expected_bytes = _state_bytes(engine)
    var runtime = _cpu_engine[DType.float32](engine, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)], "batch-load", ModelLossInput.mse([Float32(0.0)])
    )
    # When: The initialized parameter owner projects its state twice without mutation.
    var first = _dump(engine)
    var second = _dump(engine)
    var first_bytes = first.bytes()
    var second_bytes = second.bytes()
    var artifact = _dump_artifact(first)
    # Then: Bytes and identity are exact and the live runtime cache remains usable.
    assert_equal(first_bytes, expected_bytes)
    assert_equal(second_bytes, first_bytes)
    assert_equal(artifact.byte_count(), UInt64(len(first_bytes)))
    assert_equal(artifact.sha256(), _hash(first_bytes))
    assert_equal(
        artifact.parameter_generation_id(), engine.parameter_generation_id()
    )
    assert_equal(_dump_artifact(second).sha256(), artifact.sha256())
    assert_equal(runtime.has_forward_cache(), True)
    _ = runtime.execute_backward("batch-load")
    assert_equal(runtime.has_forward_cache(), False)


def test_should_round_trip_dump_when_target_has_distinct_same_shape_state() raises:
    # Given: Same-shape engines with distinct parameter generations.
    var source = _initialize(_state_model(), 1)
    var target = _initialize(_state_model(), 0)
    var source_dump = _dump(source)
    var source_bytes = source_dump.bytes()
    var source_artifact = _dump_artifact(source_dump)
    # When: The target loads the public dump and projects its adopted state again.
    _load(target, source_bytes, source_artifact)
    var target_dump = _dump(target)
    var target_artifact = _dump_artifact(target_dump)
    # Then: The inverse projection preserves every byte and both authenticated identities.
    assert_equal(target_dump.bytes(), source_bytes)
    assert_equal(target_artifact.byte_count(), source_artifact.byte_count())
    assert_equal(target_artifact.sha256(), source_artifact.sha256())
    assert_equal(
        target_artifact.parameter_generation_id(),
        source_artifact.parameter_generation_id(),
    )


def test_should_preserve_fingerprint_when_round_tripping_later_generation() raises:
    # Given: A checkpoint binding retains a later generation independently of its parameter bytes.
    var source = _initialize(_state_model(), 1)
    var target = _initialize(_state_model(), 0)
    var bytes = _state_bytes(source)
    var digest = _hash(bytes)
    var generation = String(
        "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
    )
    var artifact: EngineStateArtifact
    try:
        artifact = EngineStateArtifact(
            UInt64(len(bytes)),
            digest,
            generation,
            source.parameter_fingerprint_sha256(),
        )
    except error:
        raise Error("unexpected_state_artifact_refusal:" + error.identifier())
    # When: Load adopts saved freshness and dump emits a new immutable native checkpoint.
    _load(target, bytes, artifact)
    var dumped = _dump(target)
    var observed = _dump_artifact(dumped)
    # Then: All bytes and independent identities round-trip unchanged.
    assert_equal(dumped.bytes(), bytes)
    assert_equal(observed.sha256(), digest)
    assert_equal(observed.parameter_generation_id(), generation)
    assert_equal(
        observed.parameter_fingerprint_sha256(),
        source.parameter_fingerprint_sha256(),
    )
    assert_equal(observed.parameter_fingerprint_sha256() == generation, False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
