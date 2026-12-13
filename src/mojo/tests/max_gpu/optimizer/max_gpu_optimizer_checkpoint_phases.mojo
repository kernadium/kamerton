"""Ordered checkpoint transport refusal continuation and resumed-byte assertions."""

from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelLossInput,
)
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    load_model_optimizer_checkpoint,
)
from tests.max_gpu.optimizer.max_gpu_optimizer_checkpoint_support import (
    _CheckpointContinuation,
    _CheckpointFixture,
    _ResumedCheckpoint,
    _checkpoint_fixture,
    _reload_checkpoint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _device_uint8_values,
)
from tests.max_gpu.training.max_gpu_training_phase_support import _trainer_step


def _assert_loaded_checkpoint[
    hybrid: Bool
](mut fixture: _CheckpointFixture) raises:
    ref context = fixture.trainer.engine._backend._state.context
    ref physical = fixture.trainer.buffers
    assert_equal(_device_uint64(context, physical.update_count.buf), UInt64(7))
    assert_equal(
        fixture.trainer.resident_state.continuity.value().initialization_sha256,
        fixture.initialization_sha,
    )
    assert_equal(
        fixture.trainer.resident_state.continuity.value().generation,
        fixture.trainer.parameter_generation_id(),
    )
    assert_equal(
        fixture.trainer.resident_state.continuity.value().checkpoint_source_configuration_sha256,
        fixture.historical_sha,
    )
    var first = _device_fp32_bits(context, physical.first_beta_products.buf)
    var second = _device_fp32_bits(context, physical.second_beta_products.buf)
    for index in range(len(first)):
        assert_equal(first[index], UInt32(0x3F000000))
        assert_equal(second[index], UInt32(0x3F400000))
    var q8_count = 0
    for index in range(len(physical.parameter_states)):
        ref parameter = physical.parameter_states[index]
        if len(parameter.fp32_first) != 0:
            var moments = _device_fp32_bits(
                context, parameter.fp32_first[0].buf
            )
            for bits in moments:
                assert_equal(bits, UInt32(0x3E000000))
        else:
            q8_count += 1
            var codes = _device_uint8_values(
                context, parameter.q8_first_codes[0].buf
            )
            for code in codes:
                assert_equal(code, UInt8(255))
            var scales = _device_fp32_bits(
                context, parameter.q8_second_scales[0].buf
            )
            for bits in scales:
                assert_equal(bits, UInt32(0x3E800000))
    assert_equal(q8_count != 0, hybrid)


def _assert_checkpoint_join_refused(
    mut fixture: _CheckpointFixture,
    before_generation: String,
) raises:
    """The same refused ingress must preserve the current generation/count."""
    var refusal = String("not_refused")
    var ops = MaxGpuOptimizerOps[DType.float32]()
    try:
        _ = load_model_optimizer_checkpoint[MaxGpuOptimizerOps[DType.float32]](
            fixture.trainer.engine,
            ops,
            fixture.source,
            fixture.configuration,
            fixture.candidate,
            fixture.continuity,
        )
    except error:
        refusal = String(error)
    assert_equal(refusal, "model_checkpoint:join_refused")
    assert_equal(fixture.trainer.parameter_generation_id(), before_generation)
    assert_equal(
        _device_uint64(
            fixture.trainer.engine._backend._state.context,
            fixture.trainer.buffers.update_count.buf,
        ),
        UInt64(7),
    )


def _assert_checkpoint_refusals(
    mut fixture: _CheckpointFixture,
) raises -> String:
    var before_generation = fixture.trainer.parameter_generation_id()
    fixture.continuity.parameter_seed += 1
    _assert_checkpoint_join_refused(fixture, before_generation)
    fixture.continuity.parameter_seed -= 1
    fixture.candidate._optimizer_state._cohort_ages._first_beta_product_bits[
        0
    ] = 0x7FC00000
    _assert_checkpoint_join_refused(fixture, before_generation)
    fixture.candidate._optimizer_state._cohort_ages._first_beta_product_bits[
        0
    ] = 0x3F000000
    return before_generation^


def _continue_checkpoint(
    mut fixture: _CheckpointFixture,
    before_generation: String,
) raises -> _CheckpointContinuation:
    var input = List[Float32]()
    var target = List[Float32]()
    for _ in range(2 * Int(fixture.model.input_width())):
        input.append(0.125)
    for _ in range(2 * Int(fixture.model.output_width())):
        target.append(0.0)
    _ = fixture.trainer.engine.execute_forward(
        input,
        "checkpoint-cache-guard",
        ModelLossInput.mse(target.copy()),
        ForwardOutputCapture.omit(),
    )
    var refusal = String("not_refused")
    try:
        _ = fixture.trainer.publish_checkpoint(fixture.configuration)
    except error:
        refusal = String(error)
    assert_equal(refusal, "model_checkpoint:terminal_state_refused")
    assert_equal(fixture.trainer.has_forward_cache(), True)
    _ = fixture.trainer.engine.execute_backward("checkpoint-cache-guard")
    _ = _trainer_step(fixture.trainer, input, target, "checkpoint-continuation")
    assert_equal(
        _device_uint64(
            fixture.trainer.engine._backend._state.context,
            fixture.trainer.buffers.update_count.buf,
        ),
        UInt64(8),
    )
    assert_equal(
        fixture.trainer.parameter_generation_id() == before_generation, False
    )
    var publication = fixture.trainer.publish_checkpoint(fixture.configuration)
    var artifact_generation: String
    try:
        artifact_generation = (
            publication.parameters.artifact().parameter_generation_id()
        )
    except _:
        raise Error("checkpoint_generation_refused")
    assert_equal(artifact_generation, fixture.trainer.parameter_generation_id())
    return _CheckpointContinuation(input^, target^, publication^)


def _assert_resumed_checkpoint(
    mut resumed: _ResumedCheckpoint,
    fixture: _CheckpointFixture,
    continuation: _CheckpointContinuation,
) raises:
    var reloaded_configuration_sha: String
    try:
        reloaded_configuration_sha = (
            resumed.candidate.source_configuration_sha256()
        )
    except _:
        raise Error("checkpoint_historical_configuration_refused")
    assert_equal(reloaded_configuration_sha, fixture.historical_sha)
    assert_equal(
        resumed.trainer.parameter_generation_id(),
        fixture.trainer.parameter_generation_id(),
    )
    assert_equal(
        _device_uint64(
            resumed.trainer.engine._backend._state.context,
            resumed.trainer.buffers.update_count.buf,
        ),
        UInt64(8),
    )
    var repeated = resumed.trainer.publish_checkpoint(fixture.configuration)
    assert_equal(
        repeated.parameters.bytes(),
        continuation.publication.parameters.bytes(),
    )
    assert_equal(
        repeated.optimizer.descriptor_bytes(),
        continuation.publication.optimizer.descriptor_bytes(),
    )
    assert_equal(
        repeated.optimizer.state_tensorpack_bytes(),
        continuation.publication.optimizer.state_tensorpack_bytes(),
    )
    assert_equal(
        repeated.optimizer.neuron_reset_generation_ledger_bytes(),
        continuation.publication.optimizer.neuron_reset_generation_ledger_bytes(),
    )
    _ = _trainer_step(
        resumed.trainer,
        continuation.input,
        continuation.target,
        "checkpoint-resumed",
    )
    assert_equal(
        _device_uint64(
            resumed.trainer.engine._backend._state.context,
            resumed.trainer.buffers.update_count.buf,
        ),
        UInt64(9),
    )


def _exercise_checkpoint[hybrid: Bool]() raises:
    var fixture = _checkpoint_fixture[hybrid]()
    _assert_loaded_checkpoint[hybrid](fixture)
    var before_generation = _assert_checkpoint_refusals(fixture)
    var continuation = _continue_checkpoint(fixture, before_generation)
    var resumed = _reload_checkpoint(fixture, continuation)
    _assert_resumed_checkpoint(resumed, fixture, continuation)
