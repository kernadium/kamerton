"""AdamW32 wrong-variant, scalar moment and initial-state reset observations."""

from std.collections import List
from std.testing import assert_equal

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.optimizer import (
    OptimizerResetMaterialRequest,
    OptimizerResetMaterialResult,
    OptimizerResetSelection,
)
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from tests.graph.graph_forward_support import _initialize, _workload
from tests.max_gpu.reset.max_gpu_reset_assertions import _assert_u32_equal
from tests.max_gpu.reset.max_gpu_reset_authority_support import (
    _expected_reset_generation,
    _material_request,
    _material_result,
    _reset_authority,
)
from tests.max_gpu.reset.max_gpu_reset_q8_reference_support import (
    _selected_mask,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
)
from tests.max_gpu.training.max_gpu_training_parameter_assertions import (
    _assert_all_parameter_buffers_equal,
)
from tests.max_gpu.training.max_gpu_training_phase_support import _gpu_trainer
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def _assert_wrong_reset_variant_refusal(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    mut reference: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    request: OptimizerResetMaterialRequest,
    material: OptimizerResetMaterialResult,
    prior_generation: String,
) raises:
    # A wrong-variant reset authority refuses before any candidate publication.
    var refused = False
    try:
        var wrong_authority = _reset_authority(trainer, request, material)
        wrong_authority.configuration._optimizer = Optional(
            _hybrid_configuration()
        )
        _ = trainer.apply_reset(wrong_authority, material)
    except _:
        refused = True
    assert_equal(refused, True)
    assert_equal(trainer.parameter_generation_id(), prior_generation)
    assert_equal(trainer.resident_state.generation, prior_generation)
    _assert_all_parameter_buffers_equal(trainer.engine, reference.engine)
    ref tctx = trainer.engine._backend._state.context
    ref rctx = reference.engine._backend._state.context
    for parameter_index in range(len(reference.buffers.parameter_states)):
        ref observed = trainer.buffers.parameter_states[parameter_index]
        ref retained = reference.buffers.parameter_states[parameter_index]
        assert_equal(observed.uses_blockwise_q8(), False)
        _assert_u32_equal(
            _device_fp32_bits(tctx, observed.fp32_first[0].buf),
            _device_fp32_bits(rctx, retained.fp32_first[0].buf),
        )
        _assert_u32_equal(
            _device_fp32_bits(tctx, observed.fp32_second[0].buf),
            _device_fp32_bits(rctx, retained.fp32_second[0].buf),
        )


def _assert_adamw32_reset_moment_image(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    mut reference: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
) raises:
    ref tctx = trainer.engine._backend._state.context
    ref rctx = reference.engine._backend._state.context
    var rows = _selected_mask(4096, 64, True)
    var columns = _selected_mask(4096, 64, False)
    for parameter_index in range(len(reference.buffers.parameter_states)):
        ref retained = reference.buffers.parameter_states[parameter_index]
        ref observed = trainer.buffers.parameter_states[parameter_index]
        var first = _device_fp32_bits(rctx, retained.fp32_first[0].buf)
        var second = _device_fp32_bits(rctx, retained.fp32_second[0].buf)
        for logical_index in range(len(first)):
            var selected = False
            if parameter_index == 2 or parameter_index == 3:
                selected = rows[logical_index] != 0
            elif parameter_index == 4:
                selected = columns[logical_index] != 0
            if selected:
                first[logical_index] = UInt32(0)
                second[logical_index] = UInt32(0)
        _assert_u32_equal(
            _device_fp32_bits(tctx, observed.fp32_first[0].buf), first
        )
        _assert_u32_equal(
            _device_fp32_bits(tctx, observed.fp32_second[0].buf), second
        )


def _assert_initial_adamw32_reset(
    model: ModelConfiguration,
    selections: List[OptimizerResetSelection],
) raises:
    var trainer = _gpu_trainer[DType.float32](
        _initialize(model, UInt64(0x123)), _workload(1), _configuration()
    )
    var initial_request = _material_request(trainer, selections)
    var initial_material = _material_result(model, initial_request)
    var initial_authority = _reset_authority(
        trainer, initial_request, initial_material
    )
    var initial_expected_generation = _expected_reset_generation(
        initial_authority
    )
    var initial_generation = trainer.apply_reset(
        initial_authority, initial_material
    )
    assert_equal(initial_generation, initial_expected_generation)
    assert_equal(
        initial_generation == trainer.engine.parameter_fingerprint_sha256(),
        False,
    )
    assert_equal(
        _device_uint64(
            trainer.engine._backend._state.context,
            trainer.buffers.update_count.buf,
        ),
        UInt64(0),
    )
    assert_equal(
        trainer.resident_state.continuity.value().ledger.entry_count(),
        UInt64(2),
    )
    assert_equal(
        trainer.resident_state.continuity.value()
        .last_reset_evidence.value()
        .reset_artifacts()
        .event_payload(),
        initial_authority.evidence.reset_artifacts().event_payload(),
    )
    _authenticate_trainer_fingerprint(trainer)
