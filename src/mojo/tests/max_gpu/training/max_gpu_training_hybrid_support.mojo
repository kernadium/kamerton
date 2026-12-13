"""Same-route two-step hybrid repeats and unchanged atomic refusal checks.

Numerical accuracy is not established by these development tests.
"""

from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.model_forward_port import (
    ForwardOutputCapture,
    ModelLossInput,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainStepResult,
    ModelTrainer,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
    _optimizer_storage_image,
    _trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _device_uint8_values,
    _store_fp32_bits,
    _store_uint64,
)
from tests.max_gpu.training.max_gpu_training_parameter_assertions import (
    _assert_all_parameter_buffers_equal,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_authority,
    _trainer_step,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
    _hybrid_values,
)


def _assert_hybrid_overflow_refusal[
    dtype: DType
](
    mut hybrid: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    stable_generation: String,
    stable_first_codes: List[UInt8],
) raises:
    ref context = hybrid.engine._backend._state.context
    var inputs = _hybrid_values(64, 6)
    var targets = _hybrid_values(64, 12)
    _store_uint64(context, hybrid.buffers.update_count.buf, UInt64.MAX)
    var authority = _trainer_authority(hybrid, inputs, targets)
    var overflow_error = String("not_refused")
    try:
        _ = hybrid.execute_resident_train_step(
            authority,
            ModelLossInput.mse(targets.copy()),
            "hybrid-refusal-retry",
            ForwardOutputCapture.omit(),
        )
    except error:
        overflow_error = error.message()
    assert_equal(overflow_error, "optimizer:update_count_overflow")
    assert_equal(hybrid.parameter_generation_id(), stable_generation)
    assert_equal(
        _device_uint8_values(
            context, hybrid.buffers.parameter_states[0].q8_first_codes[0].buf
        ),
        stable_first_codes,
    )


def _assert_hybrid_invalid_scale_refusals[
    dtype: DType
](
    mut hybrid: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    stable_generation: String,
    stable_first_codes: List[UInt8],
) raises:
    ref context = hybrid.engine._backend._state.context
    var inputs = _hybrid_values(64, 6)
    var targets = _hybrid_values(64, 12)
    _store_uint64(context, hybrid.buffers.update_count.buf, UInt64(2))
    var original_scales = _device_fp32_bits(
        context, hybrid.buffers.parameter_states[0].q8_first_scales[0].buf
    )
    var noncanonical_scales = original_scales.copy()
    noncanonical_scales[0] = UInt32(0)
    _store_fp32_bits(
        context,
        hybrid.buffers.parameter_states[0].q8_first_scales[0].buf,
        noncanonical_scales,
    )
    var authority = _trainer_authority(hybrid, inputs, targets)
    var noncanonical_error = String("not_refused")
    try:
        _ = hybrid.execute_resident_train_step(
            authority,
            ModelLossInput.mse(targets.copy()),
            "hybrid-refusal-retry",
            ForwardOutputCapture.omit(),
        )
    except error:
        noncanonical_error = error.message()
    assert_equal(noncanonical_error, "optimizer:invalid_q8_state")
    assert_equal(hybrid.parameter_generation_id(), stable_generation)
    assert_equal(
        _device_uint8_values(
            context, hybrid.buffers.parameter_states[0].q8_first_codes[0].buf
        ),
        stable_first_codes,
    )
    var malformed_scales = original_scales.copy()
    malformed_scales[0] = UInt32(0x7FC00000)
    _store_fp32_bits(
        context,
        hybrid.buffers.parameter_states[0].q8_first_scales[0].buf,
        malformed_scales,
    )
    var malformed_error = String("not_refused")
    try:
        _ = hybrid.execute_resident_train_step(
            authority,
            ModelLossInput.mse(targets.copy()),
            "hybrid-refusal-retry",
            ForwardOutputCapture.omit(),
        )
    except error:
        malformed_error = error.message()
    assert_equal(malformed_error, "optimizer:invalid_q8_state")
    assert_equal(hybrid.parameter_generation_id(), stable_generation)


def _assert_hybrid_step[
    dtype: DType
](
    mut hybrid: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    mut replica: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    result: ModelTrainStepResult,
    expected_count: UInt64,
) raises:
    # Then: Two actual executions of the same q8 route repeat their stored bytes.
    assert_equal(_trainer_fingerprint(hybrid), _trainer_fingerprint(replica))
    assert_equal(result.after_generation, hybrid.parameter_generation_id())
    assert_equal(
        hybrid.parameter_generation_id(), hybrid.resident_state.generation
    )
    assert_equal(result.after_generation == result.before_generation, False)
    _authenticate_trainer_fingerprint(hybrid)
    _authenticate_trainer_fingerprint(replica)
    _assert_all_parameter_buffers_equal(hybrid.engine, replica.engine)
    assert_equal(
        _optimizer_storage_image(hybrid), _optimizer_storage_image(replica)
    )
    assert_equal(
        _device_uint64(
            hybrid.engine._backend._state.context,
            hybrid.buffers.update_count.buf,
        ),
        expected_count,
    )
    assert_equal(
        _device_uint64(
            replica.engine._backend._state.context,
            replica.buffers.update_count.buf,
        ),
        expected_count,
    )


def _check_two_resident_hybrid_q8_steps[dtype: DType]() raises:
    # Given: Two independent instances of one threshold-eligible q8 GPU route.
    var model = _model(
        block_count=1,
        input_width=64,
        model_width=64,
        intermediate_width=64,
        output_width=64,
        output_bias=True,
    )
    var workload = _workload(1)
    var hybrid_optimizer = _hybrid_configuration()
    var replica = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, hybrid_optimizer
    )
    var hybrid = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, hybrid_optimizer
    )
    var initial_generation = hybrid.parameter_generation_id()
    var initial_fingerprint = _trainer_fingerprint(hybrid)
    var inputs = _hybrid_values(64, 0)
    var targets = _hybrid_values(64, 5)
    # When: Each same-route instance takes two resident q8 updates.
    var first_replica = _trainer_step(
        replica, inputs, targets, "hybrid-replica-step-one"
    )
    var first_hybrid = _trainer_step(
        hybrid, inputs, targets, "hybrid-device-step-one"
    )
    assert_equal(first_hybrid.before_generation, initial_generation)
    assert_equal(first_replica.before_generation, initial_generation)
    assert_equal(
        first_hybrid.after_generation, hybrid.parameter_generation_id()
    )
    assert_equal(
        first_replica.after_generation, replica.parameter_generation_id()
    )
    assert_equal(hybrid.parameter_generation_id() == initial_generation, False)
    assert_equal(_trainer_fingerprint(hybrid) == initial_fingerprint, False)
    _assert_hybrid_step(hybrid, replica, first_hybrid, UInt64(1))
    inputs = _hybrid_values(64, 3)
    targets = _hybrid_values(64, 9)
    _ = _trainer_step(replica, inputs, targets, "hybrid-replica-step-two")
    var second_hybrid = _trainer_step(
        hybrid, inputs, targets, "hybrid-device-step-two"
    )
    # Then: Same-route words repeat; numerical accuracy remains unestablished.
    _assert_hybrid_step(hybrid, replica, second_hybrid, UInt64(2))
    var stable_generation = hybrid.parameter_generation_id()
    var stable_first_codes = _device_uint8_values(
        hybrid.engine._backend._state.context,
        hybrid.buffers.parameter_states[0].q8_first_codes[0].buf,
    )
    _assert_hybrid_overflow_refusal(
        hybrid, stable_generation, stable_first_codes
    )
    _assert_hybrid_invalid_scale_refusals(
        hybrid, stable_generation, stable_first_codes
    )
