"""Complete same-route optimizer storage images for repeat and rollback checks."""

from max.gpu.host import DeviceContext
from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelParameterOptimizerBuffers,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import GpuBufferSlot
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint8_values,
)


def _append_parameter_storage_image(
    context: DeviceContext,
    mut parameter: ModelParameterOptimizerBuffers[
        GpuBufferSlot[DType.float32], GpuBufferSlot[DType.uint8]
    ],
    mut image: List[UInt64],
) raises:
    if parameter.uses_blockwise_q8():
        for value in _device_uint8_values(
            context, parameter.q8_first_codes[0].buf
        ):
            image.append(UInt64(value))
        for value in _device_fp32_bits(
            context, parameter.q8_first_scales[0].buf
        ):
            image.append(UInt64(value))
        for value in _device_uint8_values(
            context, parameter.q8_second_codes[0].buf
        ):
            image.append(UInt64(value))
        for value in _device_fp32_bits(
            context, parameter.q8_second_scales[0].buf
        ):
            image.append(UInt64(value))
    else:
        for value in _device_fp32_bits(context, parameter.fp32_first[0].buf):
            image.append(UInt64(value))
        for value in _device_fp32_bits(context, parameter.fp32_second[0].buf):
            image.append(UInt64(value))


def _optimizer_storage_image[
    dtype: DType
](mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]]) raises -> List[UInt64]:
    """Test-only complete state observation, excluding the advancing counter."""
    var image = List[UInt64]()
    ref context = trainer.engine._backend._state.context
    for index in range(len(trainer.buffers.parameter_states)):
        ref parameter = trainer.buffers.parameter_states[index]
        _append_parameter_storage_image(context, parameter, image)
    for value in _device_fp32_bits(
        context, trainer.buffers.first_beta_products.buf
    ):
        image.append(UInt64(value))
    for value in _device_fp32_bits(
        context, trainer.buffers.second_beta_products.buf
    ):
        image.append(UInt64(value))
    return image^


def _trainer_fingerprint[
    dtype: DType
](mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]]) raises -> String:
    try:
        return trainer.parameter_fingerprint_sha256()
    except error:
        raise Error(error.message())


def _authenticate_trainer_fingerprint[
    dtype: DType
](mut trainer: ModelTrainer[MaxGpuOptimizerOps[dtype]]) raises:
    var actual = trainer.ops.compute_parameter_fingerprint(
        trainer.engine._backend,
        trainer.engine._masters,
        trainer.fingerprint_template,
        trainer.fingerprint_offsets,
    )
    assert_equal(actual, _trainer_fingerprint(trainer))
