"""Independent scalar reset material and complete expected parameter images."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    GraphParameterRole,
    ModelConfiguration,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.optimizer import OptimizerResetSelection
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _store_fp32_bits,
)
from tests.optimizer.reset.optimizer_reset_material_support import (
    _material_values,
)


def _replace_rows(
    mut destination: List[UInt32],
    first: List[UInt32],
    second: List[UInt32],
):
    for index in range(len(first)):
        destination[64 + index] = first[index]
        destination[128 + index] = second[index]


def _replace_columns(
    mut destination: List[UInt32],
    first: List[UInt32],
    second: List[UInt32],
):
    for row in range(64):
        destination[row * 64 + 1] = first[row]
        destination[row * 64 + 2] = second[row]


@fieldwise_init
struct _ResetParameterImage(Movable):
    var up_parameter: List[UInt32]
    var gate_parameter: List[UInt32]
    var down_parameter: List[UInt32]


def _expected_hybrid_reset_parameters(
    mut engine: ModelEngine[MaxGpuComputeBackend[DType.float32]],
    model: ModelConfiguration,
    selections: List[OptimizerResetSelection],
) raises -> _ResetParameterImage:
    ref context = engine._backend._state.context
    var up_parameter = _device_fp32_bits(
        context, engine._masters.blocks[0].up_projection_weight.buf
    )
    var gate_parameter = _device_fp32_bits(
        context, engine._masters.blocks[0].gate_projection_weight.buf
    )
    var down_parameter = _device_fp32_bits(
        context, engine._masters.blocks[0].down_projection_weight.buf
    )
    var first_up = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_up_projection_weight,
        selections[0],
    )
    var second_up = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_up_projection_weight,
        selections[1],
    )
    var first_gate = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_gate_projection_weight,
        selections[0],
    )
    var second_gate = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_gate_projection_weight,
        selections[1],
    )
    var first_down = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_down_projection_weight,
        selections[0],
    )
    var second_down = _material_values(
        model,
        AuthenticatedInitializationInput(UInt64(0x123)),
        GraphParameterRole.block_down_projection_weight,
        selections[1],
    )
    _replace_rows(up_parameter, first_up, second_up)
    _replace_rows(gate_parameter, first_gate, second_gate)
    _replace_columns(down_parameter, first_down, second_down)
    return _ResetParameterImage(up_parameter^, gate_parameter^, down_parameter^)


def _apply_reset_expected_material(
    mut up: List[UInt32],
    mut gate: List[UInt32],
    mut down: List[UInt32],
    model: ModelConfiguration,
    initialization_input: AuthenticatedInitializationInput,
    selections: List[OptimizerResetSelection],
) raises:
    _replace_rows(
        up,
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_up_projection_weight,
            selections[0],
        ),
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_up_projection_weight,
            selections[1],
        ),
    )
    _replace_rows(
        gate,
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_gate_projection_weight,
            selections[0],
        ),
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_gate_projection_weight,
            selections[1],
        ),
    )
    _replace_columns(
        down,
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_down_projection_weight,
            selections[0],
        ),
        _material_values(
            model,
            initialization_input,
            GraphParameterRole.block_down_projection_weight,
            selections[1],
        ),
    )


def _seed_reset_reference_parameters(
    mut reference: ModelEngine[MaxGpuComputeBackend[DType.float32]],
    model: ModelConfiguration,
    selections: List[OptimizerResetSelection],
) raises:
    ref context = reference._backend._state.context
    var initialization_input = AuthenticatedInitializationInput(UInt64(0x123))
    var up = _device_fp32_bits(
        context, reference._masters.blocks[0].up_projection_weight.buf
    )
    var gate = _device_fp32_bits(
        context, reference._masters.blocks[0].gate_projection_weight.buf
    )
    var down = _device_fp32_bits(
        context, reference._masters.blocks[0].down_projection_weight.buf
    )
    _apply_reset_expected_material(
        up, gate, down, model, initialization_input, selections
    )
    _store_fp32_bits(
        context, reference._masters.blocks[0].up_projection_weight.buf, up
    )
    _store_fp32_bits(
        context, reference._masters.blocks[0].gate_projection_weight.buf, gate
    )
    _store_fp32_bits(
        context, reference._masters.blocks[0].down_projection_weight.buf, down
    )
