"""Complete before-image and independent touched-block q8 reset expectations."""

from std.collections import List

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.optimizer import OptimizerResetSelection
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from tests.max_gpu.reset.max_gpu_reset_parameter_support import (
    _ResetParameterImage,
    _expected_hybrid_reset_parameters,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _device_uint8_values,
)
from tests.max_gpu.training.max_gpu_training_q8_reference_support import (
    _ExpectedQ8,
    _cpu_decode_q8,
    _cpu_encode_q8,
)


def _selected_mask(
    element_count: Int,
    row_stride: Int,
    selected_rows: Bool,
) -> List[UInt8]:
    var result = List[UInt8](capacity=element_count)
    for logical_index in range(element_count):
        var coordinate = (
            logical_index
            // row_stride if selected_rows else logical_index
            % row_stride
        )
        result.append(UInt8(1 if coordinate == 1 or coordinate == 2 else 0))
    return result^


def _expected_reset_q8(
    prior_codes: List[UInt8],
    prior_scales: List[UInt32],
    codebook: List[Float32],
    selected: List[UInt8],
    second_moment: Bool,
) -> _ExpectedQ8:
    var logical = _cpu_decode_q8(prior_codes, prior_scales, codebook)
    var codes = prior_codes.copy()
    var scales = prior_scales.copy()
    for start in range(0, len(logical), 256):
        var stop = min(start + 256, len(logical))
        var touched = False
        for index in range(start, stop):
            if selected[index] != 0:
                logical[index] = UInt32(0)
                touched = True
        if not touched:
            # OPT-STATE-001 absmax is from original values, not decoded endpoints.
            continue
        var block = List[UInt32](capacity=stop - start)
        for index in range(start, stop):
            block.append(logical[index])
        var encoded = _cpu_encode_q8(block, codebook, second_moment)
        scales[start // 256] = encoded.scale_bits[0]
        for index in range(start, stop):
            codes[index] = encoded.codes[index - start]
    return _ExpectedQ8(codes^, scales^)


@fieldwise_init
struct _HybridResetImage(Movable):
    var parameters: _ResetParameterImage
    var prior_input_first_codes: List[UInt8]
    var prior_input_first_scales: List[UInt32]
    var prior_up_first_codes: List[UInt8]
    var prior_up_first_scales: List[UInt32]
    var expected_up_first: _ExpectedQ8
    var expected_up_second: _ExpectedQ8
    var expected_gate_first: _ExpectedQ8
    var expected_gate_second: _ExpectedQ8
    var expected_down_first: _ExpectedQ8
    var expected_down_second: _ExpectedQ8
    var prior_first_products: List[UInt32]
    var prior_second_products: List[UInt32]
    var prior_update_count: UInt64


def _expected_reset_parameter_moment[
    second: Bool
](
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    parameter_index: Int,
    codebook: List[Float32],
    selected: List[UInt8],
) raises -> _ExpectedQ8:
    ref context = trainer.engine._backend._state.context
    ref state = trainer.buffers.parameter_states[parameter_index]
    if second:
        return _expected_reset_q8(
            _device_uint8_values(context, state.q8_second_codes[0].buf),
            _device_fp32_bits(context, state.q8_second_scales[0].buf),
            codebook,
            selected,
            True,
        )
    return _expected_reset_q8(
        _device_uint8_values(context, state.q8_first_codes[0].buf),
        _device_fp32_bits(context, state.q8_first_scales[0].buf),
        codebook,
        selected,
        False,
    )


def _capture_hybrid_reset_image(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    model: ModelConfiguration,
    selections: List[OptimizerResetSelection],
    signed: List[Float32],
    unsigned: List[Float32],
) raises -> _HybridResetImage:
    var parameters = _expected_hybrid_reset_parameters(
        trainer.engine, model, selections
    )
    ref context = trainer.engine._backend._state.context
    var row_mask = _selected_mask(4096, 64, True)
    var column_mask = _selected_mask(4096, 64, False)
    var prior_input_first_codes = _device_uint8_values(
        context, trainer.buffers.parameter_states[0].q8_first_codes[0].buf
    )
    var prior_input_first_scales = _device_fp32_bits(
        context, trainer.buffers.parameter_states[0].q8_first_scales[0].buf
    )
    var prior_up_first_codes = _device_uint8_values(
        context, trainer.buffers.parameter_states[2].q8_first_codes[0].buf
    )
    var prior_up_first_scales = _device_fp32_bits(
        context, trainer.buffers.parameter_states[2].q8_first_scales[0].buf
    )
    var expected_up_first = _expected_reset_q8(
        prior_up_first_codes,
        prior_up_first_scales,
        signed,
        row_mask,
        False,
    )
    var expected_up_second = _expected_reset_parameter_moment[True](
        trainer, 2, unsigned, row_mask
    )
    var expected_gate_first = _expected_reset_parameter_moment[False](
        trainer, 3, signed, row_mask
    )
    var expected_gate_second = _expected_reset_parameter_moment[True](
        trainer, 3, unsigned, row_mask
    )
    var expected_down_first = _expected_reset_parameter_moment[False](
        trainer, 4, signed, column_mask
    )
    var expected_down_second = _expected_reset_parameter_moment[True](
        trainer, 4, unsigned, column_mask
    )
    var prior_first_products = _device_fp32_bits(
        context, trainer.buffers.first_beta_products.buf
    )
    var prior_second_products = _device_fp32_bits(
        context, trainer.buffers.second_beta_products.buf
    )
    var prior_update_count = _device_uint64(
        context, trainer.buffers.update_count.buf
    )
    return _HybridResetImage(
        parameters^,
        prior_input_first_codes^,
        prior_input_first_scales^,
        prior_up_first_codes^,
        prior_up_first_scales^,
        expected_up_first^,
        expected_up_second^,
        expected_gate_first^,
        expected_gate_second^,
        expected_down_first^,
        expected_down_second^,
        prior_first_products^,
        prior_second_products^,
        prior_update_count,
    )
