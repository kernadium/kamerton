"""Complete device-parameter observations and same-route adoption repeats.

Numerical accuracy is not established by these structural/repeat checks.
Never use CPU-route outputs as GPU correctness gates.
"""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainStepResult,
    ModelTrainer,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _input_values,
    _mse_target_values,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
    _optimizer_storage_image,
    _trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_step,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def _assert_parameter_buffers_equal(
    left_context: DeviceContext,
    mut left: DeviceBuffer[DType.float32],
    right_context: DeviceContext,
    mut right: DeviceBuffer[DType.float32],
) raises:
    assert_equal(
        _device_fp32_bits(left_context, left),
        _device_fp32_bits(right_context, right),
    )


def _assert_all_parameter_buffers_equal[
    dtype: DType
](
    mut left: ModelEngine[MaxGpuComputeBackend[dtype]],
    mut right: ModelEngine[MaxGpuComputeBackend[dtype]],
) raises:
    ref lctx = left._backend._state.context
    ref rctx = right._backend._state.context
    _assert_parameter_buffers_equal(
        lctx,
        left._masters.input_projection_weight.buf,
        rctx,
        right._masters.input_projection_weight.buf,
    )
    assert_equal(len(left._masters.blocks), len(right._masters.blocks))
    for block_index in range(len(left._masters.blocks)):
        _assert_parameter_buffers_equal(
            lctx,
            left._masters.blocks[block_index].normalization_scale.buf,
            rctx,
            right._masters.blocks[block_index].normalization_scale.buf,
        )
        _assert_parameter_buffers_equal(
            lctx,
            left._masters.blocks[block_index].up_projection_weight.buf,
            rctx,
            right._masters.blocks[block_index].up_projection_weight.buf,
        )
        _assert_parameter_buffers_equal(
            lctx,
            left._masters.blocks[block_index].gate_projection_weight.buf,
            rctx,
            right._masters.blocks[block_index].gate_projection_weight.buf,
        )
        _assert_parameter_buffers_equal(
            lctx,
            left._masters.blocks[block_index].down_projection_weight.buf,
            rctx,
            right._masters.blocks[block_index].down_projection_weight.buf,
        )
    _assert_parameter_buffers_equal(
        lctx,
        left._masters.final_normalization_scale.buf,
        rctx,
        right._masters.final_normalization_scale.buf,
    )
    _assert_parameter_buffers_equal(
        lctx,
        left._masters.output_projection_weight.buf,
        rctx,
        right._masters.output_projection_weight.buf,
    )
    assert_equal(
        len(left._masters.output_bias), len(right._masters.output_bias)
    )
    if len(left._masters.output_bias) == 1:
        _assert_parameter_buffers_equal(
            lctx,
            left._masters.output_bias[0].buf,
            rctx,
            right._masters.output_bias[0].buf,
        )


def _assert_resident_adamw_receipt[
    dtype: DType
](
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    result: ModelTrainStepResult,
    initial_generation: String,
) raises:
    assert_equal(result.before_generation, initial_generation)
    assert_equal(result.after_generation, trainer.parameter_generation_id())
    assert_equal(result.after_generation, trainer.resident_state.generation)
    assert_equal(result.after_generation == initial_generation, False)
    assert_equal(len(result.loss_bits), 1)
    assert_equal(trainer.has_forward_cache(), False)
    assert_equal(
        _device_uint64(
            trainer.engine._backend._state.context,
            trainer.buffers.update_count.buf,
        ),
        UInt64(1),
    )
    _authenticate_trainer_fingerprint(trainer)


def _check_resident_adamw_adoption[dtype: DType]() raises:
    """Two actual GPU runs adopt and repeat; they confer no accuracy admission."""
    var model = _model(block_count=2, output_width=3, output_bias=True)
    var workload = _workload(2)
    var first_generation = String()
    var first_fingerprint = String()
    var first_state = List[UInt64]()
    for run_index in range(2):
        var source = _initialize(model, UInt64(0x123))
        var trainer = _gpu_trainer[dtype](source^, workload, _configuration())
        var initial_generation = trainer.parameter_generation_id()
        var initial_fingerprint = _trainer_fingerprint(trainer)
        var initial_state = _optimizer_storage_image(trainer)
        var result = _trainer_step(
            trainer, _input_values(), _mse_target_values(), "gpu-train-step"
        )
        _assert_resident_adamw_receipt(trainer, result, initial_generation)
        var state = _optimizer_storage_image(trainer)
        assert_equal(state == initial_state, False)
        var step_fingerprint = _trainer_fingerprint(trainer)
        assert_equal(step_fingerprint == initial_fingerprint, False)
        if run_index == 0:
            first_generation = trainer.parameter_generation_id()
            first_fingerprint = step_fingerprint
            first_state = state^
        else:
            assert_equal(trainer.parameter_generation_id(), first_generation)
            assert_equal(step_fingerprint, first_fingerprint)
            assert_equal(state, first_state)
