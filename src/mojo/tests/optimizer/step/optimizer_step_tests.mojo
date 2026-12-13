"""BDD coverage for atomic authenticated AdamW32 updates on ModelTrainer."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.optimizer import (
    NeuronResetGenerationEntry,
    OptimizerFreezeSelection,
    OptimizerMomentKind,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.optimizer.device_program.max_gpu_adamw32 import (
    _AdamW32DeviceScalars,
)
from tests.graph.graph_forward_support import _model, _workload
from tests.optimizer.state.optimizer_state_create_support import _source
from tests.optimizer.step.optimizer_step_support import (
    _INITIALIZATION_SHA256,
    _GradientTable,
    _apply_cpu_step,
    _config_sha256,
    _configuration,
    _cpu_step_refusal,
    _current,
    _kat_element,
    _output_weight_index,
    _published_moment_bits,
    _published_parameter_bits,
    _published_product_bits,
    _source_parameter_bits,
    _step_authority,
    _step_config,
)


def test_should_match_every_one_step_scalar_word_when_updating_the_retained_two_element_vector() raises:
    # Given: the frozen two-element AdamW32 scalar vector.
    var configuration = _configuration()
    # When: Each independent element crosses the exact production scalar law.
    var positive = _kat_element(
        configuration, UInt32(0x3F800000), UInt32(0x3F000000)
    )
    var negative = _kat_element(
        configuration, UInt32(0xC0000000), UInt32(0xBE800000)
    )
    # Then: Parameter and both moment words equal the canonical reference KAT.
    assert_equal(positive[0], UInt32(0x3F7D2F1B))
    assert_equal(positive[1], UInt32(0x3D4CCCD0))
    assert_equal(positive[2], UInt32(0x39831200))
    assert_equal(negative[0], UInt32(0xBFFE76C9))
    assert_equal(negative[1], UInt32(0xBCCCCCD0))
    assert_equal(negative[2], UInt32(0x38831200))


def test_should_match_external_one_step_adamw32_words_when_applying_external_scalar_kat_gradients() raises:
    # Given: Fresh state and exact external scalar-KAT gradients.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=1,
        model_width=2,
        intermediate_width=1,
    )
    var configuration = _configuration()
    var source = _source(model)
    var gradients = _GradientTable(model)
    var output_index = _output_weight_index(model)
    gradients.set_bits(output_index, 0, UInt32(0x3F000000))
    gradients.set_bits(output_index, 1, UInt32(0xBE800000))
    var current = _current(model, source, configuration)
    # When: One complete AdamW32 step is applied on shipping ModelTrainer[CpuOptimizerOps].
    var publication = _apply_cpu_step(
        model, configuration, source, gradients, current, List[UInt64]()
    )
    var cfg_sha = publication.configuration_sha256
    # Then: Moment, cohort-age, generation, and parameter words are exact.
    assert_equal(
        _published_parameter_bits(publication, output_index, 0),
        UInt64(0x3F2E936A),
    )
    assert_equal(
        _published_parameter_bits(publication, output_index, 1),
        UInt64(0x3E67A7C0),
    )
    var first = _published_moment_bits(
        publication, output_index, OptimizerMomentKind.first
    )
    var second = _published_moment_bits(
        publication, output_index, OptimizerMomentKind.second
    )
    assert_equal(first[0], UInt32(0x3D4CCCD0))
    assert_equal(first[1], UInt32(0xBCCCCCD0))
    assert_equal(second[0], UInt32(0x39831200))
    assert_equal(second[1], UInt32(0x38831200))
    for cohort in range(Int(publication.state_and_ledger.cohort_count())):
        assert_equal(
            _published_product_bits(
                publication, OptimizerMomentKind.first, UInt64(cohort)
            ),
            UInt32(0x3F666666),
        )
        assert_equal(
            _published_product_bits(
                publication, OptimizerMomentKind.second, UInt64(cohort)
            ),
            UInt32(0x3F7FBE77),
        )
    assert_equal(publication.state_and_ledger.update_count(), UInt64(1))
    assert_equal(
        publication.source._engine.parameter_generation_id(),
        publication.state_and_ledger.parameter_generation_id(),
    )
    assert_equal(
        publication.state_and_ledger.initialization_event_identity_sha256(),
        _INITIALIZATION_SHA256,
    )
    assert_equal(publication.state_and_ledger.ledger_entry_count(), UInt64(0))
    assert_equal(
        publication.state_and_ledger.has_source_configuration_identity(), True
    )
    var successor_cfg: String
    try:
        successor_cfg = (
            publication.state_and_ledger.source_configuration_sha256()
        )
    except error:
        raise Error("unexpected_source_config_refusal:" + error.identifier())
    assert_equal(successor_cfg, cfg_sha)


def test_should_refuse_invalid_live_state_when_typed_state_age_or_ledger_is_mutated() raises:
    # Given: Otherwise valid live state with one typed moment, age, or ledger fault.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=1,
        model_width=2,
        intermediate_width=1,
    )
    var configuration = _configuration()
    var source = _source(model)
    var gradients = _GradientTable(model)
    for fault in range(5):
        var current = _current(model, source, configuration)
        if fault == 0:
            current._optimizer_state._parameter_states[
                0
            ]._first_moment._fp32_bits[0] = UInt32(0x7FC00000)
        elif fault == 1:
            current._optimizer_state._parameter_states[
                0
            ]._second_moment._fp32_bits[0] = UInt32(0xBF800000)
        elif fault == 2:
            current._optimizer_state._cohort_ages._first_beta_product_bits[
                0
            ] = UInt32(0x80000000)
        elif fault == 3:
            current._optimizer_state._cohort_ages._second_beta_product_bits = (
                List[UInt32]()
            )
        else:
            current._neuron_reset_generation_ledger._entries.append(
                NeuronResetGenerationEntry(
                    UInt64(model.block_count()), UInt64(0), UInt32(1)
                )
            )
        # When: ModelTrainer admission validates that mutated predecessor.
        var refusal = _cpu_step_refusal(
            model, configuration, source, gradients, current, List[UInt64]()
        )
        # Then: Each mutated predecessor is refused before any update runs.
        assert_equal(refusal != "not_refused", True, String(fault))


def test_should_preserve_every_frozen_cohort_except_update_receipt_when_all_update_cohorts_are_frozen() raises:
    # Given: Every complete cohort is selected while gradients are nonzero.
    var model = _model(
        output_bias=True,
        output_width=2,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )
    var configuration = _configuration()
    var source = _source(model)
    var gradients = _GradientTable(model, UInt32(0x3F800000))
    var current = _current(model, source, configuration)
    var frozen = List[UInt64]()
    for cohort in range(Int(current.cohort_count())):
        frozen.append(UInt64(cohort))
    # When: ModelTrainer receives an all-frozen selection.
    var publication = _apply_cpu_step(
        model, configuration, source, gradients, current, frozen
    )
    # Then: Parameters, moments, and products are bit-identical and update_count advances.
    for parameter_index in range(
        Int(publication.source._engine.parameter_count())
    ):
        var logical_parameter_index = UInt64(parameter_index)
        var first = _published_moment_bits(
            publication, logical_parameter_index, OptimizerMomentKind.first
        )
        var second = _published_moment_bits(
            publication, logical_parameter_index, OptimizerMomentKind.second
        )
        for logical_index in range(len(first)):
            assert_equal(
                _published_parameter_bits(
                    publication, logical_parameter_index, UInt64(logical_index)
                ),
                _source_parameter_bits(
                    source, logical_parameter_index, UInt64(logical_index)
                ),
            )
            assert_equal(first[logical_index], UInt32(0))
            assert_equal(second[logical_index], UInt32(0))
    for cohort in range(Int(publication.state_and_ledger.cohort_count())):
        assert_equal(
            _published_product_bits(
                publication, OptimizerMomentKind.first, UInt64(cohort)
            ),
            UInt32(0x3F800000),
        )
        assert_equal(
            _published_product_bits(
                publication, OptimizerMomentKind.second, UInt64(cohort)
            ),
            UInt32(0x3F800000),
        )
    assert_equal(publication.state_and_ledger.update_count(), UInt64(1))


def test_should_freeze_complete_output_cohort_and_exclude_bias_from_decay_when_only_the_output_cohort_is_selected() raises:
    # Given: Nonzero gradients, output bias, and only the final output cohort frozen.
    var model = _model(
        output_bias=True,
        output_width=2,
        input_width=2,
        model_width=2,
        intermediate_width=3,
    )
    var configuration = _configuration()
    var source = _source(model)
    var gradients = _GradientTable(model, UInt32(0x3F800000))
    var current = _current(model, source, configuration)
    var final_cohort = current.cohort_count() - 1
    var frozen: List[UInt64] = [final_cohort]
    var output_weight = _output_weight_index(model)
    var output_bias = output_weight + 1
    # When: One partially frozen step executes on ModelTrainer.
    var publication = _apply_cpu_step(
        model, configuration, source, gradients, current, frozen
    )
    # Then: The final weight row and bias scalar stay frozen as one cohort.
    assert_equal(
        _published_parameter_bits(publication, output_weight, 2),
        _source_parameter_bits(source, output_weight, 2),
    )
    assert_equal(
        _published_parameter_bits(publication, output_weight, 3),
        _source_parameter_bits(source, output_weight, 3),
    )
    assert_equal(
        _published_parameter_bits(publication, output_bias, 1),
        _source_parameter_bits(source, output_bias, 1),
    )
    assert_equal(
        _published_moment_bits(
            publication, output_weight, OptimizerMomentKind.first
        )[2],
        UInt32(0),
    )
    assert_equal(
        _published_moment_bits(
            publication, output_bias, OptimizerMomentKind.first
        )[1],
        UInt32(0),
    )
    assert_equal(
        _published_product_bits(
            publication, OptimizerMomentKind.first, final_cohort
        ),
        UInt32(0x3F800000),
    )
    assert_equal(
        _published_product_bits(
            publication, OptimizerMomentKind.first, final_cohort - 1
        ),
        UInt32(0x3F666666),
    )
    assert_equal(
        _published_parameter_bits(publication, output_bias, 0)
        == _source_parameter_bits(source, output_bias, 0),
        False,
    )


def test_should_refuse_invalid_inputs_before_publication_when_authenticating_adjacent_gradient_and_selection_mutations() raises:
    # Given: Adjacent duplicate freeze, bad gradient digest, and nonfinite gradient faults.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=1,
        model_width=2,
        intermediate_width=1,
    )
    var configuration = _configuration()
    var source = _source(model)
    var current = _current(model, source, configuration)
    var empty = List[UInt64]()
    var duplicate: List[UInt64] = [UInt64(1), UInt64(1)]
    var valid_grads = _GradientTable(model)
    var nonfinite = _GradientTable(model)
    nonfinite.set_bits(0, 0, UInt32(0x7FC00000))
    # When: Each malformed request crosses the trainer update boundary.
    var duplicate_error = _cpu_step_refusal(
        model, configuration, source, valid_grads, current, duplicate
    )
    var digest_error = _cpu_step_refusal(
        model, configuration, source, valid_grads, current, empty, True
    )
    var finite_error = _cpu_step_refusal(
        model, configuration, source, nonfinite, current, empty
    )
    # Then: Each attempt yields its stable refusal without publishing a successor.
    assert_equal(duplicate_error, "invalid_freeze_selection")
    assert_equal(digest_error, "trainer:gradient_identity_mismatch")
    assert_equal(finite_error, "optimizer:gradient_nonfinite_refused")


def test_should_preserve_raw_scalars_when_preparing_the_device_hyperparameters() raises:
    # Given: resolved scalars with distinct cohort geometry and arithmetic values.
    var scalars = _AdamW32DeviceScalars(
        cohort_base=3,
        cohort_stride=7,
        cohort_mapping=2,
        beta_one=Float32(0.9),
        beta_two=Float32(0.95),
        learning_rate=Float32(0.01),
        optimizer_epsilon=Float32(1e-8),
        weight_decay=Float32(0.125),
        decay_enabled=1,
    )
    # When: the device program prepares its existing ordered scalar-law operands.
    var hyperparameters = scalars.hyperparameters()
    # Then: every raw field retains its value and the decay flag remains enabled.
    assert_equal(scalars.cohort_base, Int32(3))
    assert_equal(scalars.cohort_stride, Int32(7))
    assert_equal(scalars.cohort_mapping, Int32(2))
    assert_equal(hyperparameters.beta_one, scalars.beta_one)
    assert_equal(hyperparameters.beta_two, scalars.beta_two)
    assert_equal(hyperparameters.learning_rate, scalars.learning_rate)
    assert_equal(hyperparameters.epsilon, scalars.optimizer_epsilon)
    assert_equal(hyperparameters.weight_decay, scalars.weight_decay)
    assert_equal(hyperparameters.decay_enabled, True)


def test_should_disable_decay_when_the_raw_device_flag_is_zero() raises:
    # Given: already-selected raw operands for an update without decay.
    var scalars = _AdamW32DeviceScalars(
        cohort_base=0,
        cohort_stride=1,
        cohort_mapping=0,
        beta_one=Float32(0.9),
        beta_two=Float32(0.95),
        learning_rate=Float32(0.01),
        optimizer_epsilon=Float32(1e-8),
        weight_decay=Float32(0.125),
        decay_enabled=0,
    )
    # When: the device program prepares its existing ordered scalar-law operands.
    var hyperparameters = scalars.hyperparameters()
    # Then: zero still means no decay, without changing the stored scalar value.
    assert_equal(hyperparameters.decay_enabled, False)
    assert_equal(hyperparameters.weight_decay, scalars.weight_decay)


def _authority_construction_refusal(
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    opt: OptimizerConfiguration,
    *,
    cfg_sha: String,
    operand_sha: String,
) raises -> String:
    var cfg = _step_config(model, workload, opt)
    try:
        var freeze = OptimizerFreezeSelection(model, List[UInt64]())
        _ = _OptimizerDeviceUpdateAuthority(
            configuration=cfg^,
            configuration_sha256=cfg_sha,
            source_generation=String("1" * 64),
            source_update_count=UInt64(0),
            initialization_sha256=_INITIALIZATION_SHA256,
            parameter_seed=UInt64(0),
            input_identity=List[UInt8]([UInt8(1)]),
            target_identity=List[UInt8]([UInt8(2)]),
            freeze_identity=List[UInt8]([UInt8(3)]),
            operand_sha256=operand_sha,
            target_bits=List[UInt32]([UInt32(0)]),
            input_f32=List[Float32]([Float32(0)]),
            target_f32=List[Float32]([Float32(0)]),
            freeze_selection=freeze^,
        )
    except error:
        return error.identifier()
    return String("not_refused")


def test_should_refuse_invalid_authority_digests_and_tampered_rebind_when_constructing_or_rebinding() raises:
    # Given: Valid step config/model plus malformed config/operand digests and rebind faults.
    var model = _model(
        output_bias=False,
        output_width=1,
        input_width=1,
        model_width=2,
        intermediate_width=1,
    )
    var workload = _workload()
    var opt = _configuration()
    var valid_gen = String("1" * 64)
    var next_gen = String("2" * 64)
    var valid_cfg_sha = _config_sha256(_step_config(model, workload, opt))
    # When: Invalid config/operand digests construct authorities, and rebind sees bad gen or tampering.
    var bad_cfg_err = _authority_construction_refusal(
        model,
        workload,
        opt,
        cfg_sha="BAD_CFG_SHA",
        operand_sha=String("a" * 64),
    )
    var bad_op_err = _authority_construction_refusal(
        model,
        workload,
        opt,
        cfg_sha=valid_cfg_sha,
        operand_sha="BAD_OPERAND_SHA",
    )
    var authority = _step_authority(
        model, workload, opt, valid_gen, UInt64(0), List[UInt64]()
    )
    var bad_rebind_gen_err = String("not_refused")
    try:
        authority.rebind_source(
            source_generation="BAD_GEN", source_update_count=UInt64(1)
        )
    except error:
        bad_rebind_gen_err = error.identifier()
    var gen_after_bad_rebind = authority.source_generation
    var count_after_bad_rebind = authority.source_update_count
    authority.freeze_selection._frozen_cohort_ordinals.append(UInt64(0))
    var tampered_rebind_err = String("not_refused")
    try:
        authority.rebind_source(
            source_generation=next_gen, source_update_count=UInt64(1)
        )
    except error:
        tampered_rebind_err = error.identifier()
    var clean = _step_authority(
        model, workload, opt, valid_gen, UInt64(0), List[UInt64]()
    )
    try:
        clean.rebind_source(
            source_generation=next_gen, source_update_count=UInt64(1)
        )
        clean._require_record_authentication()
    except error:
        raise Error("valid_rebind_failed:" + error.identifier())
    # Then: Each malformed digest and tampered rebind refuses atomically while valid rebind authenticates.
    assert_equal(bad_cfg_err, "invalid_configuration_sha256")
    assert_equal(bad_op_err, "parameter_transaction_refused")
    assert_equal(bad_rebind_gen_err, "invalid_parameter_generation_id")
    assert_equal(gen_after_bad_rebind, valid_gen)
    assert_equal(count_after_bad_rebind, UInt64(0))
    assert_equal(tampered_rebind_err, "parameter_transaction_refused")
    assert_equal(authority.source_generation, valid_gen)
    assert_equal(authority.source_update_count, UInt64(0))
    assert_equal(clean.source_generation, next_gen)
    assert_equal(clean.source_update_count, UInt64(1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
