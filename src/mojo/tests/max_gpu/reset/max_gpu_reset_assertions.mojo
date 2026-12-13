"""Ordered reset parameter/moment/receipt and post-reset continuity assertions."""

from std.collections import List
from std.testing import assert_equal

from kamerton_mojo.configuration import ModelConfiguration
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceResetAuthority,
)
from kamerton_mojo.optimizer.state_support.state_dump import (
    _encode_neuron_reset_ledger,
)
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
from tests.max_gpu.reset.max_gpu_reset_q8_reference_support import (
    _HybridResetImage,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _device_uint8_values,
)
from tests.max_gpu.training.max_gpu_training_phase_support import _trainer_step
from tests.max_gpu.training.max_gpu_training_q8_reference_support import (
    _ExpectedQ8,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_values,
)
from tests.tensor_view_support import _assert_list_equal


def _assert_u8_equal(observed: List[UInt8], expected: List[UInt8]) raises:
    _assert_list_equal(observed, expected)


def _assert_u32_equal(observed: List[UInt32], expected: List[UInt32]) raises:
    _assert_list_equal(observed, expected)


def _assert_reset_q8_state(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    parameter_index: Int,
    expected_first: _ExpectedQ8,
    expected_second: _ExpectedQ8,
) raises:
    ref context = trainer.engine._backend._state.context
    ref state = trainer.buffers.parameter_states[parameter_index]
    _assert_u8_equal(
        _device_uint8_values(context, state.q8_first_codes[0].buf),
        expected_first.codes,
    )
    _assert_u32_equal(
        _device_fp32_bits(context, state.q8_first_scales[0].buf),
        expected_first.scale_bits,
    )
    _assert_u8_equal(
        _device_uint8_values(context, state.q8_second_codes[0].buf),
        expected_second.codes,
    )
    _assert_u32_equal(
        _device_fp32_bits(context, state.q8_second_scales[0].buf),
        expected_second.scale_bits,
    )


def _assert_hybrid_reset_parameter_image(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    before: _HybridResetImage,
) raises:
    ref context = trainer.engine._backend._state.context
    _assert_u32_equal(
        _device_fp32_bits(
            context, trainer.engine._masters.blocks[0].up_projection_weight.buf
        ),
        before.parameters.up_parameter,
    )
    _assert_u32_equal(
        _device_fp32_bits(
            context,
            trainer.engine._masters.blocks[0].gate_projection_weight.buf,
        ),
        before.parameters.gate_parameter,
    )
    _assert_u32_equal(
        _device_fp32_bits(
            context,
            trainer.engine._masters.blocks[0].down_projection_weight.buf,
        ),
        before.parameters.down_parameter,
    )
    _assert_reset_q8_state(
        trainer, 2, before.expected_up_first, before.expected_up_second
    )
    _assert_reset_q8_state(
        trainer, 3, before.expected_gate_first, before.expected_gate_second
    )
    _assert_reset_q8_state(
        trainer, 4, before.expected_down_first, before.expected_down_second
    )
    _assert_u8_equal(
        _device_uint8_values(
            context, trainer.buffers.parameter_states[0].q8_first_codes[0].buf
        ),
        before.prior_input_first_codes,
    )
    _assert_u32_equal(
        _device_fp32_bits(
            context, trainer.buffers.parameter_states[0].q8_first_scales[0].buf
        ),
        before.prior_input_first_scales,
    )
    var observed_up_codes = _device_uint8_values(
        context, trainer.buffers.parameter_states[2].q8_first_codes[0].buf
    )
    for index in range(256, len(observed_up_codes)):
        assert_equal(
            observed_up_codes[index], before.prior_up_first_codes[index]
        )
    var observed_up_scales = _device_fp32_bits(
        context, trainer.buffers.parameter_states[2].q8_first_scales[0].buf
    )
    for index in range(1, len(observed_up_scales)):
        assert_equal(
            observed_up_scales[index], before.prior_up_first_scales[index]
        )


def _assert_hybrid_reset_products(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    before: _HybridResetImage,
) raises:
    ref context = trainer.engine._backend._state.context
    var observed_first_products = _device_fp32_bits(
        context, trainer.buffers.first_beta_products.buf
    )
    var observed_second_products = _device_fp32_bits(
        context, trainer.buffers.second_beta_products.buf
    )
    for index in range(len(before.prior_first_products)):
        if index == 129 or index == 130:
            assert_equal(observed_first_products[index], UInt32(0x3F800000))
            assert_equal(observed_second_products[index], UInt32(0x3F800000))
        else:
            assert_equal(
                observed_first_products[index],
                before.prior_first_products[index],
            )
            assert_equal(
                observed_second_products[index],
                before.prior_second_products[index],
            )
    assert_equal(
        _device_uint64(context, trainer.buffers.update_count.buf),
        before.prior_update_count,
    )


def _assert_hybrid_reset_continuation(
    mut trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    model: ModelConfiguration,
    authority: _OptimizerDeviceResetAuthority,
    expected_generation: String,
    prior_update_count: UInt64,
) raises:
    var historical_event = authority.evidence.reset_artifacts().event_payload()
    var historical_ledger = (
        authority.evidence.reset_artifacts().generation_ledger_payload()
    )
    _ = _trainer_step(
        trainer,
        _hybrid_values(64, 0),
        _hybrid_values(64, 5),
        "reset-continuation",
    )
    assert_equal(
        _device_uint64(
            trainer.engine._backend._state.context,
            trainer.buffers.update_count.buf,
        ),
        prior_update_count + 1,
    )
    assert_equal(
        trainer.parameter_generation_id() == expected_generation, False
    )
    assert_equal(
        trainer.resident_state.continuity.value()
        .last_reset_evidence.value()
        .reset_artifacts()
        .event_payload(),
        historical_event,
    )
    var observed_ledger: List[UInt8]
    try:
        observed_ledger = _encode_neuron_reset_ledger(
            model, trainer.resident_state.continuity.value().ledger
        )
    except error:
        raise Error(
            "unexpected_reset_continuation_ledger_refusal:" + error.identifier()
        )
    assert_equal(observed_ledger, historical_ledger)
    assert_equal(trainer.has_forward_cache(), False)
    _authenticate_trainer_fingerprint(trainer)


def _assert_reset_receipt_and_event(
    trainer: ModelTrainer[MaxGpuOptimizerOps[DType.float32]],
    next_generation: String,
    authority: _OptimizerDeviceResetAuthority,
    prior_generation: String,
    expected_generation: String,
) raises:
    assert_equal(next_generation, trainer.parameter_generation_id())
    assert_equal(next_generation, trainer.resident_state.generation)
    assert_equal(next_generation == prior_generation, False)
    assert_equal(next_generation, expected_generation)
    assert_equal(
        next_generation == trainer.engine.parameter_fingerprint_sha256(), False
    )
    assert_equal(
        trainer.resident_state.continuity.value()
        .last_reset_evidence.value()
        .reset_artifacts()
        .event_payload(),
        authority.evidence.reset_artifacts().event_payload(),
    )
