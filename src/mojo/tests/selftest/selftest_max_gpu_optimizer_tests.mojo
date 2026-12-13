"""Actual independent device applies and pre-adoption supplied-gradient refusal."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.native.native_paths import native_cwd
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.selftest.selftest_numeric_phase import (
    _NumericSelftestResult,
)
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    _JoinedModelOptimizerFixture,
    _optimizer_row,
    _prepare_gpu_optimizer_fixture,
    execute_max_gpu_optimizer_selftests,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
    _prepare_optimizer_fixture,
)
from kamerton_mojo.runner.snapshot.snapshot_json import array, field
from tests.selftest.selftest_graph_tests import _capture


def _exercise(mode: String) raises:
    var fixtures = _capture()
    var results: List[_NumericSelftestResult]
    try:
        results = execute_max_gpu_optimizer_selftests(
            native_cwd(), fixtures, mode
        )
    except error:
        raise Error("max_optimizer_selftest_refused:" + error.message())
    assert_equal(len(results), 16)
    for index in range(len(results)):
        ref result = results[index]
        assert_equal(result.numeric_mode, mode)
        assert_equal(result.disposition, "no_evidence")
        assert_equal(result.comparison_count > 0, True)
        assert_equal(
            result.observed_byte_count, UInt64(len(result.observed_bytes))
        )
        var variant = "adamw32" if index < 8 else "hybrid_blockwise_adamw8bit"
        assert_equal(
            result.phase,
            variant
            + "/apply0"
            + String((index % 8) // 2 + 1)
            + ("/master_parameters" if index % 2 == 0 else "/optimizer_state"),
        )
        var observed_digest: String
        try:
            observed_digest = _digest(result.observed_bytes)
        except _:
            raise Error("max_optimizer_digest_refused")
        assert_equal(observed_digest, result.observed_sha256)


def test_should_collect_independent_applies_as_no_evidence_when_mode_is_fp32() raises:
    # Given: The helper authenticates fp32 apply fixtures for both optimizers.
    # When: Independent actual MAX applies collect their observed terminal bytes.
    _exercise("fp32")
    # Then: The helper verifies counts and digests without promoting qualification.


def test_should_collect_independent_applies_as_no_evidence_when_mode_is_bf16() raises:
    # Given: The helper authenticates bf16 apply fixtures for both optimizers.
    # When: Independent actual MAX applies collect their observed terminal bytes.
    _exercise("bf16")
    # Then: The helper verifies counts and digests without promoting qualification.


def _exercise_refused_update_authority(
    mut joined: _JoinedModelOptimizerFixture[MaxGpuOptimizerOps[DType.float32]],
    prepared: _PreparedOptimizerFixture,
    update_count: UInt64,
) raises:
    ref trainer = joined.trainer
    ref authority = joined.authority
    # Deliberately mutate the physical count: failure inside candidate execution
    # must leave the resident trainer intact, not only reject ingress identities.
    trainer.buffers.update_count = trainer.ops.upload_u64(
        trainer.engine._backend, [update_count + 7]
    )
    var wrong_count = trainer.publish_checkpoint(prepared.configuration)
    var refusal = String("not_refused")
    try:
        _ = trainer.apply_supplied_gradients(
            authority,
            prepared.gradient_records,
            prepared.gradient_payload.reference().sha256(),
        )
    except error:
        refusal = error.message()
    assert_equal(refusal, "trainer:parameter_generation_mismatch")
    var restored = trainer.publish_checkpoint(prepared.configuration)
    assert_equal(restored.parameters.bytes(), wrong_count.parameters.bytes())
    assert_equal(
        restored.optimizer.descriptor_bytes(),
        wrong_count.optimizer.descriptor_bytes(),
    )
    assert_equal(
        restored.optimizer.state_tensorpack_bytes(),
        wrong_count.optimizer.state_tensorpack_bytes(),
    )
    assert_equal(
        restored.optimizer.neuron_reset_generation_ledger_bytes(),
        wrong_count.optimizer.neuron_reset_generation_ledger_bytes(),
    )
    trainer.buffers.update_count = trainer.ops.upload_u64(
        trainer.engine._backend, [update_count]
    )
    try:
        _ = trainer.apply_supplied_gradients(
            authority,
            prepared.gradient_records,
            prepared.gradient_payload.reference().sha256(),
        )
    except error:
        raise Error(error.message())
    var lawful = trainer.publish_checkpoint(prepared.configuration)
    assert_equal(lawful.update_count, update_count + 1)


def test_should_preserve_actual_max_state_when_supplied_gradient_identity_is_wrong() raises:
    # Given: An authenticated independent optimizer fixture and terminal checkpoint.
    var fixtures = _capture()
    var prepared: _PreparedOptimizerFixture
    var joined: _JoinedModelOptimizerFixture[MaxGpuOptimizerOps[DType.float32]]
    try:
        var row = _optimizer_row(fixtures, "fp32")
        var variant = array(field(field(row, "comparison"), "variants"))[
            0
        ].copy()
        var manifest = _json_value(
            fixtures.referenced_content(field(variant, "source_case_manifest"))
        )
        var step = array(field(variant, "steps"))[0].copy()
        prepared = _prepare_optimizer_fixture(
            native_cwd(), manifest, step, "adamw32", "fp32"
        )
        joined = _prepare_gpu_optimizer_fixture[DType.float32](
            native_cwd(), manifest, prepared, 0, "hip"
        )
    except error:
        raise Error("max_optimizer_identity_control_refused:" + error.message())
    var before = joined.trainer.publish_checkpoint(prepared.configuration)
    var refusal = String("not_refused")
    # When: Supplied gradients claim the wrong authenticated payload identity.
    try:
        _ = joined.trainer.apply_supplied_gradients(
            joined.authority,
            prepared.gradient_records,
            String("0") * 64,
        )
    except error:
        refusal = error.message()
    # Then: State stays exact and a later update-authority refusal remains retryable.
    assert_equal(refusal, "trainer:gradient_identity_mismatch")
    var after = joined.trainer.publish_checkpoint(prepared.configuration)
    assert_equal(after.parameters.bytes(), before.parameters.bytes())
    assert_equal(
        after.optimizer.descriptor_bytes(), before.optimizer.descriptor_bytes()
    )
    assert_equal(
        after.optimizer.state_tensorpack_bytes(),
        before.optimizer.state_tensorpack_bytes(),
    )
    assert_equal(
        after.optimizer.neuron_reset_generation_ledger_bytes(),
        before.optimizer.neuron_reset_generation_ledger_bytes(),
    )
    assert_equal(joined.trainer.has_forward_cache(), False)
    _exercise_refused_update_authority(joined, prepared, before.update_count)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
