"""Physical q8 codec, hybrid continuation and freeze-authority GPU tests."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine._internal.max_gpu_q8_optimizer_adapter import (
    enqueue_max_gpu_encode_q8_moment,
)
from kamerton_mojo.engine.model_engine import (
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
    _optimizer_storage_image,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_int32,
    _device_uint64,
    _store_fp32_bits,
    _store_uint64,
    _zero_int32_buffer,
)
from tests.max_gpu.training.max_gpu_training_freeze_support import (
    _check_resident_all_frozen,
    _check_resident_mixed_freeze,
)
from tests.max_gpu.training.max_gpu_training_hybrid_support import (
    _check_two_resident_hybrid_q8_steps,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _gpu_trainer,
    _trainer_authority,
)
from tests.max_gpu.training.max_gpu_training_q8_reference_support import (
    _assert_signed_q8_edge_encoding,
    _assert_unsigned_q8_edge_encoding,
    _signed_q8_edge_bits,
    _unsigned_q8_edge_bits,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.step.optimizer_step_support import _configuration


def test_should_encode_frozen_q8_edges_when_exact_codec_runs_on_device() raises:
    # Given: Authenticated device tables and retained scale-one, midpoint,
    # subnormal, signed-zero, zero-block, and partial-block codec witnesses.
    var model = _model(
        block_count=1,
        input_width=64,
        model_width=64,
        intermediate_width=64,
        output_width=64,
        output_bias=True,
    )
    var trainer = _gpu_trainer[DType.float32](
        _initialize(model, UInt64(0x123)), _workload(1), _hybrid_configuration()
    )
    ref context = trainer.engine._backend._state.context
    var first_bits = _signed_q8_edge_bits()
    var second_bits = _unsigned_q8_edge_bits()
    var first = context.enqueue_create_buffer[DType.float32](769)
    var first_codes = context.enqueue_create_buffer[DType.uint8](769)
    var first_scales = context.enqueue_create_buffer[DType.float32](4)
    var first_status = _zero_int32_buffer(context)
    var second = context.enqueue_create_buffer[DType.float32](257)
    var second_codes = context.enqueue_create_buffer[DType.uint8](257)
    var second_scales = context.enqueue_create_buffer[DType.float32](2)
    var second_status = _zero_int32_buffer(context)
    _store_fp32_bits(context, first, first_bits)
    _store_fp32_bits(context, second, second_bits)
    # When: Both exact codec kinds execute wholly on the HIP device.
    enqueue_max_gpu_encode_q8_moment(
        context,
        first,
        first_codes,
        first_scales,
        trainer.buffers.signed_codebook[0].buf,
        False,
        first_status,
        Int32(4),
    )
    enqueue_max_gpu_encode_q8_moment(
        context,
        second,
        second_codes,
        second_scales,
        trainer.buffers.unsigned_codebook[0].buf,
        True,
        second_status,
        Int32(4),
    )
    # Then: Lower-code ties, both signed zeros, subnormal producer rows, and
    # canonical positive-zero final blocks equal the protected literal KATs.
    assert_equal(_device_int32(context, first_status), Int32(0))
    assert_equal(_device_int32(context, second_status), Int32(0))
    _assert_signed_q8_edge_encoding(context, first_codes, first_scales)
    _assert_unsigned_q8_edge_encoding(context, second_codes, second_scales)


def test_should_repeat_two_q8_steps_and_refuse_atomically_when_resident_fp32() raises:
    # Given: Two independent executions of the same resident fp32 hybrid route.
    # When: Two updates are followed by overflow and malformed-scale refusals.
    _check_two_resident_hybrid_q8_steps[DType.float32]()
    # Then: Same-route words repeat and refusals preserve authority; accuracy is unestablished.


def test_should_repeat_two_q8_steps_and_refuse_atomically_when_resident_bfloat16() raises:
    # Given: Two independent executions of the same resident bf16 hybrid route.
    # When: Two updates are followed by overflow and malformed-scale refusals.
    _check_two_resident_hybrid_q8_steps[DType.bfloat16]()
    # Then: Same-route words repeat and refusals preserve authority; accuracy is unestablished.


def test_should_refuse_step_when_authority_optimizer_variant_mismatches_trainer() raises:
    # Given: A resident AdamW32 trainer and a hybrid-q8 authority configuration.
    var model = _model(block_count=1, output_width=3)
    var trainer = _gpu_trainer[DType.float32](
        _initialize(model, UInt64(0x123)), _workload(2), _configuration()
    )
    var prior_gen = trainer.parameter_generation_id()
    var wrong_opt = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var wrong_auth = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    wrong_auth.configuration._optimizer = Optional(wrong_opt)
    var refusal = String("not_refused")
    # When: The trainer enforces variant agreement before forward/update execution.
    try:
        _ = trainer.execute_resident_train_step(
            wrong_auth,
            ModelLossInput.mse(_mse_target_values()),
            "wrong-variant",
            ForwardOutputCapture.omit(),
        )
    except error:
        refusal = error.message()
    # Then: Variant mismatch refuses without mutating state or cache.
    assert_equal(refusal, "trainer:optimizer_variant_mismatch")
    assert_equal(trainer.parameter_generation_id(), prior_gen)
    assert_equal(trainer.has_forward_cache(), False)


def test_should_advance_generation_and_preserve_storage_when_all_fp32_adamw32_cohorts_frozen() raises:
    # Given: Matching resident fp32 AdamW32 engines with every cohort frozen.
    # When: Two frozen steps consume their independently admitted caches.
    _check_resident_all_frozen[False, DType.float32]()
    # Then: Stored words stay exact while bound generations advance identically.


def test_should_advance_generation_and_preserve_storage_when_all_bf16_adamw32_cohorts_frozen() raises:
    # Given: Matching resident bf16 AdamW32 engines with every cohort frozen.
    # When: Two frozen steps consume their independently admitted caches.
    _check_resident_all_frozen[False, DType.bfloat16]()
    # Then: Stored words stay exact while bound generations advance identically.


def test_should_advance_generation_and_preserve_storage_when_all_fp32_hybrid_cohorts_frozen() raises:
    # Given: Matching resident fp32 hybrid engines with every cohort frozen.
    # When: Two frozen steps consume their independently admitted caches.
    _check_resident_all_frozen[True, DType.float32]()
    # Then: Stored words stay exact while bound generations advance identically.


def test_should_advance_generation_and_preserve_storage_when_all_bf16_hybrid_cohorts_frozen() raises:
    # Given: Matching resident bf16 hybrid engines with every cohort frozen.
    # When: Two frozen steps consume their independently admitted caches.
    _check_resident_all_frozen[True, DType.bfloat16]()
    # Then: Stored words stay exact while bound generations advance identically.


def test_should_preserve_untouched_q8_blocks_when_fp32_freeze_is_mixed() raises:
    # Given: A resident fp32 hybrid engine and replica.
    # When: Input cohorts and one intermediate cohort freeze during step two.
    _check_resident_mixed_freeze[DType.float32]()
    # Then: Untouched q8 blocks stay byte-exact and active cohorts repeat identically.


def test_should_preserve_untouched_q8_blocks_when_bf16_freeze_is_mixed() raises:
    # Given: A resident bf16 hybrid engine and replica.
    # When: Input cohorts and one intermediate cohort freeze during step two.
    _check_resident_mixed_freeze[DType.bfloat16]()
    # Then: Untouched q8 blocks stay byte-exact and active cohorts repeat identically.


def test_should_refuse_atomically_when_private_optimizer_phase_is_unbound_or_changed() raises:
    # Given: A valid live optimizer and a stale forward cache or mismatched count/policy.
    var model = _model(block_count=1, output_width=3)
    var trainer = _gpu_trainer[DType.float32](
        _initialize(model, UInt64(0x123)), _workload(2), _configuration()
    )
    ref context = trainer.engine._backend._state.context
    var prior_generation = trainer.parameter_generation_id()
    var prior_storage = _optimizer_storage_image(trainer)
    var authority = _trainer_authority(
        trainer, _input_values(), _mse_target_values()
    )
    _ = trainer.engine.execute_forward(
        _input_values(),
        "stale-cache",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var refusal = String("not_refused")
    try:
        _ = trainer.execute_resident_train_step(
            authority,
            ModelLossInput.mse(_mse_target_values()),
            "admitted",
            ForwardOutputCapture.omit(),
        )
    except error:
        refusal = error.message()
    assert_equal(refusal, "model_engine:stale_or_missing_cache")
    assert_equal(trainer.has_forward_cache(), True)
    _ = trainer.engine.execute_backward("stale-cache")
    # When: A changed actual count or post-admission freeze policy breaks its binding.
    _store_uint64(context, trainer.buffers.update_count.buf, UInt64(1))
    refusal = String("not_refused")
    try:
        _ = trainer.execute_resident_train_step(
            authority,
            ModelLossInput.mse(_mse_target_values()),
            "admitted",
            ForwardOutputCapture.omit(),
        )
    except error:
        refusal = error.message()
    assert_equal(refusal, "trainer:parameter_generation_mismatch")
    _store_uint64(context, trainer.buffers.update_count.buf, UInt64(0))
    authority.freeze_selection._frozen_cohort_ordinals.append(UInt64(0))
    refusal = String("not_refused")
    try:
        _ = trainer.execute_resident_train_step(
            authority,
            ModelLossInput.mse(_mse_target_values()),
            "admitted",
            ForwardOutputCapture.omit(),
        )
    except error:
        refusal = error.message()
    assert_equal(refusal, "trainer:parameter_transaction_refused")
    # Then: Nothing is adopted and all prior state survives every refusal.
    assert_equal(trainer.parameter_generation_id(), prior_generation)
    assert_equal(trainer.resident_state.generation, prior_generation)
    assert_equal(_optimizer_storage_image(trainer), prior_storage)
    assert_equal(
        _device_uint64(context, trainer.buffers.update_count.buf), UInt64(0)
    )
    _authenticate_trainer_fingerprint(trainer)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
