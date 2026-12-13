"""BDD coverage for hybrid q8 first updates and frozen bytes on ModelTrainer."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.optimizer import OptimizerMomentKind
from tests.graph.graph_forward_support import _model
from tests.optimizer.state.optimizer_state_create_support import (
    _codec_encoded,
    _optimizer_configuration,
    _source,
)
from tests.optimizer.step.optimizer_step_support import (
    _GradientTable,
    _apply_cpu_step,
    _cpu_step_refusal,
    _current,
    _published_parameter_bits,
    _source_parameter_bits,
)


def test_should_use_unquantized_new_moments_for_first_hybrid_parameter_update_when_both_variants_apply_the_first_update() raises:
    # Given: Identical initial parameters and genuinely eligible q8 matrices.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var source = _source(model)
    var adam = _optimizer_configuration("adamw32")
    var hybrid = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var adam_current = _current(model, source, adam)
    var hybrid_current = _current(model, source, hybrid)
    var frozen = List[UInt64]()
    var adam_gradient = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    var hybrid_gradient = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    # When: Both variants apply their first update through the same FP32 law.
    var expected = _apply_cpu_step(
        model, adam, source, adam_gradient, adam_current, frozen
    )
    var actual = _apply_cpu_step(
        model, hybrid, source, hybrid_gradient, hybrid_current, frozen
    )
    # Then: Parameter words match exactly BEFORE lossy between-step moment storage.
    for parameter in range(Int(actual.source._engine.parameter_count())):
        var bits: List[UInt64]
        try:
            bits = actual.source._engine.parameter_storage_bits_at(
                UInt64(parameter)
            )
        except error:
            raise Error("unexpected_hybrid_bits:" + error.identifier())
        for index in range(len(bits)):
            assert_equal(
                _published_parameter_bits(
                    actual, UInt64(parameter), UInt64(index)
                ),
                _published_parameter_bits(
                    expected, UInt64(parameter), UInt64(index)
                ),
            )
    assert_equal(actual.state_and_ledger.update_count(), UInt64(1))


def test_should_preserve_all_frozen_q8_bytes_and_reencode_mixed_blocks_when_comparing_all_frozen_and_mixed_candidates() raises:
    # Given: Eligible hybrid q8 matrices with a complete retained state snapshot.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var source = _source(model)
    var current = _current(model, source, configuration)
    var values = List[UInt32]()
    for _ in range(4096):
        values.append(UInt32(0x3F000000))
    current._optimizer_state._parameter_states[
        0
    ]._first_moment = _codec_encoded(values, OptimizerMomentKind.first)
    var old_codes: List[UInt8]
    var old_scales: List[UInt32]
    try:
        old_codes = current._optimizer_state.moment_q8_codes_at(
            UInt64(0), OptimizerMomentKind.first
        )
        old_scales = current._optimizer_state.moment_q8_scale_bits_at(
            UInt64(0), OptimizerMomentKind.first
        )
    except error:
        raise Error("unexpected_hybrid_read_refusal:" + error.identifier())
    var all_frozen = List[UInt64]()
    for ordinal in range(Int(current.cohort_count())):
        all_frozen.append(UInt64(ordinal))
    var gradient = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    # When: An all-frozen step precedes the mixed-block step.
    var frozen = _apply_cpu_step(
        model, configuration, source, gradient, current, all_frozen
    )
    var codes: List[UInt8]
    var scales: List[UInt32]
    try:
        codes = frozen.state_and_ledger._optimizer_state.moment_q8_codes_at(
            UInt64(0), OptimizerMomentKind.first
        )
        scales = (
            frozen.state_and_ledger._optimizer_state.moment_q8_scale_bits_at(
                UInt64(0), OptimizerMomentKind.first
            )
        )
    except error:
        raise Error("unexpected_hybrid_read_refusal:" + error.identifier())
    # Then: Frozen bytes stay exact before touched blocks are reencoded once.
    assert_equal(codes, old_codes)
    assert_equal(scales, old_scales)
    assert_equal(frozen.state_and_ledger.update_count(), UInt64(1))
    var one_frozen: List[UInt64] = [UInt64(1)]
    var mixed = _apply_cpu_step(
        model, configuration, source, gradient, current, one_frozen
    )
    try:
        codes = mixed.state_and_ledger._optimizer_state.moment_q8_codes_at(
            UInt64(0), OptimizerMomentKind.first
        )
        scales = (
            mixed.state_and_ledger._optimizer_state.moment_q8_scale_bits_at(
                UInt64(0), OptimizerMomentKind.first
            )
        )
    except error:
        raise Error("unexpected_hybrid_read_refusal:" + error.identifier())
    assert_equal(scales[0], UInt32(0x3F000000))
    for index in range(64, 128):
        assert_equal(codes[index], UInt8(255))
        assert_equal(
            _published_parameter_bits(mixed, UInt64(0), UInt64(index)),
            _source_parameter_bits(source, UInt64(0), UInt64(index)),
        )
    assert_equal(codes[0] != old_codes[0], True)


def test_should_refuse_hybrid_step_atomically_when_gradient_digest_is_corrupted() raises:
    # Given: A fresh eligible q8 state and a corrupted gradient digest.
    var model = _model(
        input_width=64, model_width=64, intermediate_width=64, output_width=64
    )
    var configuration = _optimizer_configuration("hybrid_blockwise_adamw8bit")
    var source = _source(model)
    var gradients = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    var current = _current(model, source, configuration)
    # When: The trainer update boundary checks gradient authenticity.
    var refusal = _cpu_step_refusal(
        model, configuration, source, gradients, current, List[UInt64](), True
    )
    # Then: Update refuses atomically and caller state keeps update count zero.
    assert_equal(refusal, "trainer:gradient_identity_mismatch")
    assert_equal(current.update_count(), UInt64(0))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
