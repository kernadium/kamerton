"""Complete frozen and mixed-freeze parameter/cohort observations."""

from std.testing import assert_equal

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.optimizer.state_support.state_factory import _cohort_count
from kamerton_mojo.runner.optimizer.model_trainer import ModelTrainer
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
)
from tests.max_gpu.training.max_gpu_training_parameter_assertions import (
    _assert_all_parameter_buffers_equal,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_step,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
    _hybrid_values,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def _check_resident_all_frozen[hybrid: Bool, dtype: DType]() raises:
    # Given: Two identical live states with nonzero moments after one warmup.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var workload = _workload(1)
    var opt = _hybrid_configuration() if hybrid else _configuration()
    var trainer = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, opt
    )
    var replica = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, opt
    )
    var input = _hybrid_values(64, 0)
    var target = _hybrid_values(64, 5)
    var warmup = _trainer_step(trainer, input, target, "freeze-warmup")
    var replica_warmup = _trainer_step(
        replica, input, target, "different-warmup-batch"
    )
    assert_equal(warmup.after_generation, replica_warmup.after_generation)
    var storage_before = _optimizer_storage_image(trainer)
    var fingerprint_before = _trainer_fingerprint(trainer)
    var cohort_count: UInt64
    try:
        cohort_count = _cohort_count(model)
    except _:
        raise Error("unexpected_freeze_fixture_layout_refusal")
    var frozen = List[UInt64](capacity=Int(cohort_count))
    for ordinal in range(Int(cohort_count)):
        frozen.append(UInt64(ordinal))
    var prior_generation = trainer.parameter_generation_id()
    # When: Two all-frozen transactions still commit their update events.
    for step in range(2):
        var result = _trainer_step(trainer, input, target, "all-frozen", frozen)
        var replica_result = _trainer_step(
            replica, input, target, "other-path-batch", frozen
        )
        # Then: Every stored word is retained, while deterministic bound generations advance.
        assert_equal(result.after_generation == prior_generation, False)
        assert_equal(result.after_generation, replica_result.after_generation)
        assert_equal(_trainer_fingerprint(trainer), fingerprint_before)
        assert_equal(_optimizer_storage_image(trainer), storage_before)
        _assert_all_parameter_buffers_equal(trainer.engine, replica.engine)
        assert_equal(
            _device_uint64(
                trainer.engine._backend._state.context,
                trainer.buffers.update_count.buf,
            ),
            UInt64(step + 2),
        )
        assert_equal(trainer.has_forward_cache(), False)
        _authenticate_trainer_fingerprint(trainer)
        prior_generation = result.after_generation


@fieldwise_init
struct _MixedFreezeObservations(Movable):
    """Ordered complete before-image for the mixed-freeze parameter/cohort checks."""

    var prior_input_parameter: List[UInt32]
    var prior_up_parameter: List[UInt32]
    var prior_gate_parameter: List[UInt32]
    var prior_down_parameter: List[UInt32]
    var prior_first_codes: List[UInt8]
    var prior_second_codes: List[UInt8]
    var prior_first_scales: List[UInt32]
    var prior_second_scales: List[UInt32]
    var prior_first_products: List[UInt32]
    var prior_second_products: List[UInt32]


def _capture_mixed_freeze_observations[
    dtype: DType
](
    mut hybrid: ModelTrainer[MaxGpuOptimizerOps[dtype]],
) raises -> _MixedFreezeObservations:
    ref context = hybrid.engine._backend._state.context
    var prior_input_parameter = _device_fp32_bits(
        context, hybrid.engine._masters.input_projection_weight.buf
    )
    var prior_up_parameter = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].up_projection_weight.buf
    )
    var prior_gate_parameter = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].gate_projection_weight.buf
    )
    var prior_down_parameter = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].down_projection_weight.buf
    )
    var prior_first_codes = _device_uint8_values(
        context, hybrid.buffers.parameter_states[0].q8_first_codes[0].buf
    )
    var prior_second_codes = _device_uint8_values(
        context, hybrid.buffers.parameter_states[0].q8_second_codes[0].buf
    )
    var prior_first_scales = _device_fp32_bits(
        context, hybrid.buffers.parameter_states[0].q8_first_scales[0].buf
    )
    var prior_second_scales = _device_fp32_bits(
        context, hybrid.buffers.parameter_states[0].q8_second_scales[0].buf
    )
    var prior_first_products = _device_fp32_bits(
        context, hybrid.buffers.first_beta_products.buf
    )
    var prior_second_products = _device_fp32_bits(
        context, hybrid.buffers.second_beta_products.buf
    )
    return _MixedFreezeObservations(
        prior_input_parameter^,
        prior_up_parameter^,
        prior_gate_parameter^,
        prior_down_parameter^,
        prior_first_codes^,
        prior_second_codes^,
        prior_first_scales^,
        prior_second_scales^,
        prior_first_products^,
        prior_second_products^,
    )


def _assert_mixed_freeze_observations[
    dtype: DType
](
    mut hybrid: ModelTrainer[MaxGpuOptimizerOps[dtype]],
    before: _MixedFreezeObservations,
) raises:
    ref context = hybrid.engine._backend._state.context
    # Then: Untouched q8 blocks remain byte-exact; touched mixed blocks encode once.
    assert_equal(
        _device_fp32_bits(
            context, hybrid.engine._masters.input_projection_weight.buf
        ),
        before.prior_input_parameter,
    )
    assert_equal(
        _device_uint8_values(
            context, hybrid.buffers.parameter_states[0].q8_first_codes[0].buf
        ),
        before.prior_first_codes,
    )
    assert_equal(
        _device_uint8_values(
            context, hybrid.buffers.parameter_states[0].q8_second_codes[0].buf
        ),
        before.prior_second_codes,
    )
    assert_equal(
        _device_fp32_bits(
            context, hybrid.buffers.parameter_states[0].q8_first_scales[0].buf
        ),
        before.prior_first_scales,
    )
    assert_equal(
        _device_fp32_bits(
            context, hybrid.buffers.parameter_states[0].q8_second_scales[0].buf
        ),
        before.prior_second_scales,
    )
    var next_up = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].up_projection_weight.buf
    )
    var next_gate = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].gate_projection_weight.buf
    )
    var next_down = _device_fp32_bits(
        context, hybrid.engine._masters.blocks[0].down_projection_weight.buf
    )
    for index in range(64):
        assert_equal(next_up[index], before.prior_up_parameter[index])
        assert_equal(next_gate[index], before.prior_gate_parameter[index])
        assert_equal(
            next_down[index * 64], before.prior_down_parameter[index * 64]
        )
    var next_first_products = _device_fp32_bits(
        context, hybrid.buffers.first_beta_products.buf
    )
    var next_second_products = _device_fp32_bits(
        context, hybrid.buffers.second_beta_products.buf
    )
    for ordinal in range(len(before.prior_first_products)):
        var is_frozen = ordinal < 64 or ordinal == 128
        assert_equal(
            next_first_products[ordinal]
            == before.prior_first_products[ordinal],
            is_frozen,
        )
        assert_equal(
            next_second_products[ordinal]
            == before.prior_second_products[ordinal],
            is_frozen,
        )


def _check_resident_mixed_freeze[dtype: DType]() raises:
    # Given: Two independently executed instances of the same nonzero q8 route.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var workload = _workload(1)
    var opt = _hybrid_configuration()
    var hybrid = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, opt
    )
    var replica = _gpu_trainer[dtype](
        _initialize(model, UInt64(0x123)), workload, opt
    )
    var input = _hybrid_values(64, 0)
    var target = _hybrid_values(64, 5)
    _ = _trainer_step(hybrid, input, target, "mixed-warmup")
    _ = _trainer_step(replica, input, target, "mixed-replica-warmup")
    _authenticate_trainer_fingerprint(hybrid)
    _authenticate_trainer_fingerprint(replica)
    _assert_all_parameter_buffers_equal(hybrid.engine, replica.engine)
    assert_equal(
        _optimizer_storage_image(hybrid), _optimizer_storage_image(replica)
    )
    var before = _capture_mixed_freeze_observations(hybrid)
    var frozen = List[UInt64]()
    for ordinal in range(64):
        frozen.append(UInt64(ordinal))
    frozen.append(UInt64(128))
    # When: All input cohorts and one intermediate cohort freeze, with other rows active.
    _ = _trainer_step(hybrid, input, target, "mixed-freeze", frozen)
    _ = _trainer_step(replica, input, target, "mixed-replica-freeze", frozen)
    # Then: Untouched q8 blocks remain byte-exact; touched mixed blocks encode once.
    _assert_mixed_freeze_observations(hybrid, before)
    _assert_all_parameter_buffers_equal(hybrid.engine, replica.engine)
    assert_equal(
        _optimizer_storage_image(hybrid), _optimizer_storage_image(replica)
    )
    assert_equal(_trainer_fingerprint(hybrid), _trainer_fingerprint(replica))
    assert_equal(
        hybrid.parameter_generation_id(), replica.parameter_generation_id()
    )
    assert_equal(
        _device_uint64(
            hybrid.engine._backend._state.context,
            hybrid.buffers.update_count.buf,
        ),
        UInt64(2),
    )
