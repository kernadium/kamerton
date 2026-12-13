"""Physical controls for resident zero-offload BF16 optimizer execution."""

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
from tests.max_gpu.full_graph.max_gpu_full_graph_training_tests import (
    test_should_restore_bfloat16_cache_when_adamw_count_overflows,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_authority,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def test_should_preserve_device_state_on_refusal_and_commit_without_host_offload_when_bf16_step_runs() raises:
    # Given: A resident BF16 ModelTrainer whose update stays device-resident.
    var model = _model(block_count=1, output_width=3, output_bias=True)
    var source = _initialize(model, UInt64(0x123))
    var trainer = _gpu_trainer[DType.bfloat16](
        source^, _workload(2), _configuration()
    )
    ref context = trainer.engine._backend._state.context
    var initial_generation = trainer.parameter_generation_id()
    var parameter_before = _device_fp32_bits(
        context, trainer.engine._masters.input_projection_weight.buf
    )
    var first_moment_before = _device_fp32_bits(
        context, trainer.buffers.parameter_states[0].fp32_first[0].buf
    )
    var bad_authority = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    bad_authority.source_update_count = UInt64(99)
    var refused = False
    # When: A mismatched authority refuses, then a valid resident step commits.
    try:
        _ = trainer.execute_resident_train_step(
            bad_authority,
            ModelLossInput.mse(_mse_target_values()),
            "refused-step",
            ForwardOutputCapture.omit(),
        )
    except _:
        refused = True
    assert_equal(refused, True)
    assert_equal(trainer.parameter_generation_id(), initial_generation)
    assert_equal(trainer.resident_state.generation, initial_generation)
    assert_equal(
        _device_fp32_bits(
            context, trainer.engine._masters.input_projection_weight.buf
        ),
        parameter_before,
    )
    assert_equal(
        _device_fp32_bits(
            context, trainer.buffers.parameter_states[0].fp32_first[0].buf
        ),
        first_moment_before,
    )
    var authority = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    var result = trainer.execute_resident_train_step(
        authority,
        ModelLossInput.mse(_mse_target_values()),
        "resident-commit",
        ForwardOutputCapture.omit(),
    )
    # Then: Generation advances atomically and device fingerprint stays authentic.
    assert_equal(result.before_generation, initial_generation)
    assert_equal(result.after_generation, trainer.parameter_generation_id())
    assert_equal(result.after_generation == initial_generation, False)
    assert_equal(trainer.has_forward_cache(), False)
    _authenticate_trainer_fingerprint(trainer)


def test_should_preserve_generation_when_optimizer_device_early_adoption_is_attempted() raises:
    # Given: A bf16 physical-device trainer and an exhausted optimizer update count.
    # When: The existing count-overflow control reaches postflight.
    test_should_restore_bfloat16_cache_when_adamw_count_overflows()
    # Then: No candidate is adopted and exact parameter and state authority survive.


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
