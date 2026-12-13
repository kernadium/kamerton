"""One actual MAX reverse supplies ordinary outputs and resident optimizer update."""

from std.testing import TestSuite, assert_equal

from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _input_values,
    _mse_target_values,
)
from tests.max_gpu.native.max_gpu_native_optimizer_support import _exercise
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _optimizer_storage_image,
)
from tests.max_gpu.training.max_gpu_training_device_support import _store_uint64
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_authority,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def test_should_publish_seven_train_step_artifacts_when_max_optimizer_is_adamw32() raises:
    # Given: The helper supplies authenticated fp32 and bf16 AdamW32 requests.
    # When: Each actual MAX train step produces backward and optimizer outputs.
    _exercise("adamw32", "fp32", train_step=True)
    _exercise("adamw32", "bf16", train_step=True)
    # Then: Authenticated artifacts repeat on the same GPU route; accuracy is unestablished.


def test_should_publish_seven_train_step_artifacts_when_max_optimizer_is_hybrid_q8() raises:
    # Given: The helper supplies authenticated fp32 and bf16 hybrid q8 requests.
    # When: Each actual MAX train step produces backward and optimizer outputs.
    _exercise("hybrid_blockwise_adamw8bit", "fp32", train_step=True)
    _exercise("hybrid_blockwise_adamw8bit", "bf16", train_step=True)
    # Then: Authenticated artifacts repeat on the same GPU route; accuracy is unestablished.


def _rollback[dtype: DType]() raises:
    var source = _initialize(_model(output_width=3), UInt64(0x123))
    var trainer = _gpu_trainer[dtype](source^, _workload(2), _configuration())
    var generation = trainer.parameter_generation_id()
    var authority = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    ref context = trainer.engine._backend._state.context
    # Fault after authority was authenticated. The actual candidate rejects
    # before adoption, despite terminal backward observations being available.
    _store_uint64(context, trainer.buffers.update_count.buf, UInt64(7))
    var before = _optimizer_storage_image(trainer)
    var refusal = String("not_refused")
    try:
        _ = trainer.execute_train_step_with_artifacts(
            authority, "terminal-rollback"
        )
    except error:
        refusal = error.message()
    assert_equal(refusal != "not_refused", True)
    assert_equal(trainer.parameter_generation_id(), generation)
    assert_equal(_optimizer_storage_image(trainer), before)
    _store_uint64(context, trainer.buffers.update_count.buf, UInt64(0))
    var actual = trainer.execute_train_step_with_artifacts(
        authority, "terminal-rollback"
    )
    assert_equal(actual.backward.parameter_generation_id, generation)
    assert_equal(actual.before_generation, generation)
    assert_equal(actual.after_generation != generation, True)
    assert_equal(trainer.has_forward_cache(), False)


def test_should_restore_terminal_candidate_owners_when_update_authority_refuses() raises:
    # Given: The helper invalidates the bound update count after authentication.
    # When: Actual fp32 and bf16 terminal candidates refuse adoption.
    _rollback[DType.float32]()
    _rollback[DType.bfloat16]()
    # Then: The helper verifies intact state and a lawful retry.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
