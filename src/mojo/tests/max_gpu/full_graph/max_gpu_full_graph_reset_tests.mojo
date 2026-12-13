"""Physical BDD tests for resident hybrid-q8 reset-material execution."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelLossInput,
)
from tests.max_gpu.reset.max_gpu_reset_adamw32_support import (
    _assert_adamw32_reset_moment_image,
    _assert_initial_adamw32_reset,
    _assert_wrong_reset_variant_refusal,
)
from tests.max_gpu.reset.max_gpu_reset_assertions import (
    _assert_hybrid_reset_continuation,
    _assert_hybrid_reset_parameter_image,
    _assert_hybrid_reset_products,
    _assert_reset_receipt_and_event,
    _assert_u32_equal,
)
from tests.max_gpu.reset.max_gpu_reset_authority_support import (
    _expected_reset_generation,
    _material_request,
    _material_result,
    _reset_authority,
    _reset_model,
    _selections,
    _trained_hybrid_trainer,
    _trained_optimizer_trainer,
)
from tests.max_gpu.reset.max_gpu_reset_parameter_support import (
    _seed_reset_reference_parameters,
)
from tests.max_gpu.reset.max_gpu_reset_q8_reference_support import (
    _capture_hybrid_reset_image,
)
from tests.max_gpu.training.max_gpu_training_bridge_support import (
    _authenticate_trainer_fingerprint,
)
from tests.max_gpu.training.max_gpu_training_device_support import (
    _device_fp32_bits,
    _device_uint64,
    _store_fp32_bits,
)
from tests.max_gpu.training.max_gpu_training_parameter_assertions import (
    _assert_all_parameter_buffers_equal,
)
from tests.max_gpu.training.max_gpu_training_q8_reference_support import (
    _codebook_values,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_values,
)
from tests.optimizer.reset.optimizer_reset_state_support import _FAULT_ROUTE


def test_should_encode_once_per_block_when_two_resident_hybrid_cohorts_reset() raises:
    # Given: One updated resident hybrid state and two authenticated reset
    # cohorts whose up/gate slices intersect the same q8 block.
    var model = _reset_model()
    var trainer = _trained_hybrid_trainer(model)
    var prior_generation = trainer.parameter_generation_id()
    var selections = _selections()
    var request = _material_request(trainer, selections)
    var material = _material_result(model, request)
    ref context = trainer.engine._backend._state.context
    var signed = _codebook_values(
        context, trainer.buffers.signed_codebook[0].buf
    )
    var unsigned = _codebook_values(
        context, trainer.buffers.unsigned_codebook[0].buf
    )
    var before = _capture_hybrid_reset_image(
        trainer, model, selections, signed, unsigned
    )
    # When: The physical reset builds all fresh parameter/state outputs and
    # adopts only after device validation plus generation hashing complete.
    var authority = _reset_authority(trainer, request, material)
    var expected_generation = _expected_reset_generation(authority)
    var next_generation = trainer.apply_reset(authority, material)
    # Then: Complete parameters and q8 blocks match the independent reset image.
    _assert_hybrid_reset_parameter_image(trainer, before)
    _assert_hybrid_reset_products(trainer, before)
    _assert_reset_receipt_and_event(
        trainer,
        next_generation,
        authority,
        prior_generation,
        expected_generation,
    )
    assert_equal(
        trainer.resident_state.continuity.value()
        .last_reset_evidence.value()
        .reset_artifacts()
        .generation_ledger_payload(),
        authority.evidence.reset_artifacts().generation_ledger_payload(),
    )
    _assert_hybrid_reset_continuation(
        trainer,
        model,
        authority,
        expected_generation,
        before.prior_update_count,
    )


def test_should_preserve_resident_state_and_cache_when_reset_authority_refuses() raises:
    # Given: A complete resident state, a forged provider route, and later one
    # live forward cache over the same generation.
    var model = _reset_model()
    var trainer = _trained_hybrid_trainer(model)
    ref context = trainer.engine._backend._state.context
    var stable_generation = trainer.parameter_generation_id()
    var stable_parameter = _device_fp32_bits(
        context, trainer.engine._masters.blocks[0].up_projection_weight.buf
    )
    var selections = _selections()
    var request = _material_request(trainer, selections)
    var forged = _material_result(model, request, _FAULT_ROUTE)
    # When: Material authentication and cache preflight refuse independently.
    var material_refused = False
    try:
        var forged_authority = _reset_authority(trainer, request, forged)
        _ = trainer.apply_reset(forged_authority, forged)
    except _:
        material_refused = True
    var exact = _material_result(model, request)
    var changed_count_authority = _reset_authority(trainer, request, exact)
    changed_count_authority.source_update_count += 1
    var changed_count_refused = False
    try:
        _ = trainer.apply_reset(changed_count_authority, exact)
    except _:
        changed_count_refused = True
    _ = trainer.engine.execute_forward(
        _hybrid_values(64, 3),
        "reset-cache-refusal",
        ModelLossInput.mse(_hybrid_values(64, 9)),
        ForwardOutputCapture.omit(),
    )
    var cache_authority = _reset_authority(trainer, request, exact)
    var cache_error = String("not_refused")
    try:
        _ = trainer.apply_reset(cache_authority, exact)
    except error:
        cache_error = error.message()
    # Then: Neither refusal publishes a parameter, state, generation, or cache.
    assert_equal(material_refused, True)
    assert_equal(changed_count_refused, True)
    assert_equal(cache_error, "trainer:reset_state_refused")
    assert_equal(trainer.parameter_generation_id(), stable_generation)
    assert_equal(trainer.resident_state.generation, stable_generation)
    assert_equal(trainer.has_forward_cache(), True)
    _assert_u32_equal(
        _device_fp32_bits(
            context, trainer.engine._masters.blocks[0].up_projection_weight.buf
        ),
        stable_parameter,
    )


def _exercise_corrupted_reset_refusal(
    corrupt_q8_scale: Bool, corrupted_word: UInt32
) raises -> Tuple[Int32, String]:
    var model = _reset_model()
    var trainer = _trained_hybrid_trainer(model)
    ref context = trainer.engine._backend._state.context
    var stable_generation = trainer.parameter_generation_id()
    var stable_parameter = _device_fp32_bits(
        context, trainer.engine._masters.blocks[0].up_projection_weight.buf
    )
    var malformed: List[UInt32]
    if corrupt_q8_scale:
        malformed = _device_fp32_bits(
            context, trainer.buffers.parameter_states[2].q8_first_scales[0].buf
        )
        malformed[0] = corrupted_word
        _store_fp32_bits(
            context,
            trainer.buffers.parameter_states[2].q8_first_scales[0].buf,
            malformed,
        )
    else:
        malformed = _device_fp32_bits(
            context, trainer.buffers.parameter_states[1].fp32_first[0].buf
        )
        malformed[0] = corrupted_word
        _store_fp32_bits(
            context,
            trainer.buffers.parameter_states[1].fp32_first[0].buf,
            malformed,
        )
    var selections = _selections()
    var request = _material_request(trainer, selections)
    var material = _material_result(model, request)
    var authority = _reset_authority(trainer, request, material)
    var observed_code = Int32(0)
    var observed_message = String("not_refused")
    try:
        _ = trainer.apply_reset(authority, material)
    except error:
        observed_code = error.exit_code()
        observed_message = error.message()
    assert_equal(trainer.parameter_generation_id(), stable_generation)
    assert_equal(trainer.resident_state.generation, stable_generation)
    assert_equal(trainer.has_forward_cache(), False)
    _assert_u32_equal(
        _device_fp32_bits(
            context, trainer.engine._masters.blocks[0].up_projection_weight.buf
        ),
        stable_parameter,
    )
    if corrupt_q8_scale:
        _assert_u32_equal(
            _device_fp32_bits(
                context,
                trainer.buffers.parameter_states[2].q8_first_scales[0].buf,
            ),
            malformed,
        )
    else:
        _assert_u32_equal(
            _device_fp32_bits(
                context, trainer.buffers.parameter_states[1].fp32_first[0].buf
            ),
            malformed,
        )
    return (observed_code, observed_message)


def test_should_publish_nothing_when_resident_fp32_state_is_nonfinite() raises:
    # Given: One valid resident generation whose fp32 normalization moment is
    # subsequently corrupted without changing the parameter generation.
    # When: Deterministic device validation reaches the corrupted moment.
    var refusal = _exercise_corrupted_reset_refusal(False, UInt32(0x7FC00000))
    # Then: Nonfinite refusal leaves every published owner unchanged.
    assert_equal(refusal[0], Int32(3))


def test_should_publish_nothing_when_device_q8_state_is_malformed() raises:
    # Given: An otherwise valid resident hybrid state whose first q8 scale is
    # deliberately changed to a noncanonical negative zero after setup.
    # When: Device validation detects the malformed prior image before adoption.
    var refusal = _exercise_corrupted_reset_refusal(True, UInt32(0x80000000))
    # Then: Reset refuses its prior state without publishing; the Q8-specific
    # diagnostic belongs to the optimizer update path.
    assert_equal(refusal[1], "optimizer:invalid_reset_state")


def test_should_reset_resident_adamw32_when_same_owner_authenticates() raises:
    # Given: Matching resident AdamW32 generations, without q8 storage or tables.
    var model = _reset_model()
    var trainer = _trained_optimizer_trainer[False](model)
    var reference = _trained_optimizer_trainer[False](model)
    ref tctx = trainer.engine._backend._state.context
    ref rctx = reference.engine._backend._state.context
    var prior_generation = trainer.parameter_generation_id()
    assert_equal(prior_generation, reference.parameter_generation_id())
    assert_equal(len(trainer.buffers.signed_codebook), 0)
    assert_equal(len(trainer.buffers.unsigned_codebook), 0)
    var selections = _selections()
    var request = _material_request(trainer, selections)
    var material = _material_result(model, request)
    _assert_wrong_reset_variant_refusal(
        trainer, reference, request, material, prior_generation
    )
    _seed_reset_reference_parameters(reference.engine, model, selections)
    var prior_first_products = _device_fp32_bits(
        rctx, reference.buffers.first_beta_products.buf
    )
    var prior_second_products = _device_fp32_bits(
        rctx, reference.buffers.second_beta_products.buf
    )
    var prior_count = _device_uint64(rctx, reference.buffers.update_count.buf)
    assert_equal(prior_count, UInt64(1))
    # When: The same authenticated reset owner takes its existing FP32 branch.
    var authority = _reset_authority(trainer, request, material)
    var expected_generation = _expected_reset_generation(authority)
    var next_generation = trainer.apply_reset(authority, material)
    # Then: Every parameter and moment word obeys the scalar slice transition.
    _assert_all_parameter_buffers_equal(trainer.engine, reference.engine)
    _assert_adamw32_reset_moment_image(trainer, reference)
    var first_products = _device_fp32_bits(
        tctx, trainer.buffers.first_beta_products.buf
    )
    var second_products = _device_fp32_bits(
        tctx, trainer.buffers.second_beta_products.buf
    )
    for cohort_index in range(len(first_products)):
        if cohort_index == 129 or cohort_index == 130:
            assert_equal(first_products[cohort_index], UInt32(0x3F800000))
            assert_equal(second_products[cohort_index], UInt32(0x3F800000))
        else:
            assert_equal(
                first_products[cohort_index], prior_first_products[cohort_index]
            )
            assert_equal(
                second_products[cohort_index],
                prior_second_products[cohort_index],
            )
    assert_equal(
        _device_uint64(tctx, trainer.buffers.update_count.buf), prior_count
    )
    _assert_reset_receipt_and_event(
        trainer,
        next_generation,
        authority,
        prior_generation,
        expected_generation,
    )
    assert_equal(trainer.has_forward_cache(), False)
    _authenticate_trainer_fingerprint(trainer)
    _assert_initial_adamw32_reset(model, selections)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
