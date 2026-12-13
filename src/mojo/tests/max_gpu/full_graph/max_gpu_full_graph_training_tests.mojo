"""Atomic resident AdamW adoption, same-route repeat, and rollback checks.

Numerical accuracy is not established by these development tests.
"""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.model_forward_port import (
    ForwardOutputCapture,
    ModelLossInput,
)

from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _input_values,
    _mse_target_values,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _store_uint64,
)
from tests.max_gpu.training.max_gpu_training_parameter_assertions import (
    _check_resident_adamw_adoption,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_authority,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def test_should_adopt_one_complete_generation_when_resident_adamw32_step_commits() raises:
    # Given: Two independent engines from the same FP32 resident graph fixture.
    # When: Each engine commits one resident AdamW32 training step.
    _check_resident_adamw_adoption[DType.float32]()
    # Then: Actual adoption and authenticated bytes repeat, without accuracy admission.


def test_should_adopt_one_resident_adamw32_step_when_cache_is_bfloat16() raises:
    # Given: Two independent engines with BF16 forward caches on the same route.
    # When: Each engine commits one resident AdamW32 training step.
    _check_resident_adamw_adoption[DType.bfloat16]()
    # Then: FP32 master/state adoption repeats, without a CPU-route gate.


def _exercise_count_overflow[dtype: DType](batch: String) raises:
    var model = _model(block_count=1, output_width=3, output_bias=True)
    var source = _initialize(model, UInt64(0x123))
    var trainer = _gpu_trainer[dtype](source^, _workload(2), _configuration())
    var initial_generation = trainer.parameter_generation_id()
    ref context = trainer.engine._backend._state.context
    _store_uint64(context, trainer.buffers.update_count.buf, UInt64.MAX)
    var first_moment_before = _device_fp32_bits(
        context, trainer.buffers.parameter_states[0].fp32_first[0].buf
    )
    var first_products_before = _device_fp32_bits(
        context, trainer.buffers.first_beta_products.buf
    )
    var authority = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    var overflow_error = String("not_refused")
    try:
        _ = trainer.execute_resident_train_step(
            authority,
            ModelLossInput.mse(_mse_target_values()),
            batch,
            ForwardOutputCapture.omit(),
        )
    except error:
        overflow_error = error.message()
    assert_equal(overflow_error, "optimizer:update_count_overflow")
    assert_equal(trainer.parameter_generation_id(), initial_generation)
    assert_equal(trainer.resident_state.generation, initial_generation)
    assert_equal(
        _device_uint64(context, trainer.buffers.update_count.buf), UInt64.MAX
    )
    assert_equal(
        _device_fp32_bits(
            context, trainer.buffers.parameter_states[0].fp32_first[0].buf
        ),
        first_moment_before,
    )
    assert_equal(
        _device_fp32_bits(context, trainer.buffers.first_beta_products.buf),
        first_products_before,
    )
    _authenticate_trainer_fingerprint(trainer)


def test_should_restore_cache_and_preserve_generation_when_count_overflows() raises:
    # Given: A resident FP32 trainer with a test-injected exhausted device count.
    # When: The device-side receipt detects update-count exhaustion.
    _exercise_count_overflow[DType.float32]("gpu-overflow-step")
    # Then: No candidate generation is adopted and prior bytes remain intact.


def test_should_restore_bfloat16_cache_when_adamw_count_overflows() raises:
    # Given: A resident BF16 trainer with an exhausted device count.
    # When: Postflight observes the device-side update-count refusal.
    _exercise_count_overflow[DType.bfloat16]("gpu-bf16-overflow-step")
    # Then: Master/state bytes retain prior authority.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
