"""Support fixtures for deterministic multi-block CPU optimizer parallelism tests."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    ModelConfiguration,
    OptimizerConfiguration,
    ParameterKind,
    ParameterShapeDescriptor,
)
from kamerton_mojo.optimizer import (
    OptimizerFreezeSelection,
    OptimizerMomentKind,
    OptimizerState,
)
from kamerton_mojo.optimizer.adamw32_math import (
    _AdamW32Element,
    _AdamW32Hyperparameters,
    _adamw32_values,
)
from kamerton_mojo.optimizer.cohort_mapping import _DeviceCohortMapping
from kamerton_mojo.optimizer.q8.q8_codebooks import _q8_payload
from kamerton_mojo.optimizer.q8.q8_element import _Q8_BLOCK_SIZE
from kamerton_mojo.optimizer.q8.q8_signed_codebook import (
    _SIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.optimizer.q8.q8_unsigned_codebook import (
    _UNSIGNED_Q8_CODEBOOK_BITS,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_parallel import (
    CpuEncodedQ8Moment,
    cpu_encode_q8_moment,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
    _source,
)
from tests.optimizer.step.optimizer_step_support import (
    _GradientTable,
    _apply_cpu_step,
    _current,
)


def _cohort_ordinal(mapping: _DeviceCohortMapping, offset: UInt64) -> UInt64:
    if mapping.cohort_mapping == 1:
        return UInt64(mapping.cohort_base) + offset // UInt64(
            mapping.cohort_stride
        )
    if mapping.cohort_mapping == 2:
        return UInt64(mapping.cohort_base) + offset % UInt64(
            mapping.cohort_stride
        )
    return UInt64(mapping.cohort_base) + offset


def _encode_q8_raw(
    values: List[UInt32],
    kind: OptimizerMomentKind,
    active_blocks: List[Bool],
    old_codes: List[UInt8],
    old_scales: List[UInt32],
) -> CpuEncodedQ8Moment:
    var logical = List[Float32](capacity=len(values))
    for word in values:
        logical.append(bitcast[DType.float32](word))
    var prior_scales = List[Float32](capacity=len(old_scales))
    for word in old_scales:
        prior_scales.append(bitcast[DType.float32](word))
    var touched = List[UInt8](capacity=len(active_blocks))
    for flag in active_blocks:
        touched.append(UInt8(1) if flag else UInt8(0))
    var is_second = kind == OptimizerMomentKind.second
    var codebook = _q8_payload[
        _UNSIGNED_Q8_CODEBOOK_BITS
    ]() if is_second else _q8_payload[_SIGNED_Q8_CODEBOOK_BITS]()
    return cpu_encode_q8_moment(
        logical,
        old_codes,
        prior_scales,
        codebook,
        touched,
        Int32(1) if is_second else Int32(0),
        Int32(2),
    )


def _encode_checked(
    values: List[UInt32],
    kind: OptimizerMomentKind,
    active_blocks: List[Bool],
    old_codes: List[UInt8],
    old_scales: List[UInt32],
) raises -> Tuple[List[UInt8], List[UInt32]]:
    var encoded = _encode_q8_raw(
        values, kind, active_blocks, old_codes, old_scales
    )
    if encoded.status != Int32(0):
        raise Error("encode_failed:" + String(encoded.status))
    var code_slot = encoded.codes.take()
    var scale_slot = encoded.scales.take()
    var codes = code_slot.data.copy()
    var f32_scales = scale_slot.data.copy()
    var scale_bits = List[UInt32](capacity=len(f32_scales))
    for scale in f32_scales:
        scale_bits.append(bitcast[DType.uint32](scale))
    return (codes^, scale_bits^)


def _assert_q8_step_blocks(
    expected_values: List[UInt32],
    active_blocks: List[Bool],
    kind: OptimizerMomentKind,
    zero_code: UInt8,
    observed_codes: List[UInt8],
    observed_scales: List[UInt32],
) raises:
    var total = len(expected_values)
    for block in range(len(active_blocks)):
        var start = block * _Q8_BLOCK_SIZE
        var count = min(_Q8_BLOCK_SIZE, total - start)
        var slice_values = List[UInt32](capacity=count)
        for offset in range(count):
            slice_values.append(expected_values[start + offset])
        var expected = _encode_checked(
            slice_values,
            kind,
            [active_blocks[block]],
            List[UInt8](length=count, fill=zero_code),
            [UInt32(0)],
        )
        assert_equal(observed_scales[block], expected[1][0])
        for offset in range(count):
            assert_equal(observed_codes[start + offset], expected[0][offset])


def _distinct_gradient_bits(index: Int) -> UInt32:
    var magnitude = Float32((index % 199) + 1) * Float32(0.00390625)
    var signed = -magnitude if (index % 5 == 0) else magnitude
    return bitcast[DType.uint32](signed)


def _compute_sequential_reference(
    configuration: OptimizerConfiguration,
    descriptor: ParameterShapeDescriptor,
    mapping: _DeviceCohortMapping,
    initial_params: List[UInt32],
    selection_frozen: List[Bool],
    first_betas: List[UInt32],
    second_betas: List[UInt32],
    mut expected_params: List[UInt32],
    mut expected_first: List[UInt32],
    mut expected_second: List[UInt32],
    mut active_blocks: List[Bool],
) raises:
    var decay_enabled = descriptor.kind() == ParameterKind.matrix_weight
    var hyper = _AdamW32Hyperparameters(
        configuration.beta_one(),
        configuration.beta_two(),
        configuration.learning_rate(),
        configuration.optimizer_epsilon(),
        configuration.weight_decay(),
        decay_enabled,
    )
    for index in range(len(initial_params)):
        var cohort = _cohort_ordinal(mapping, UInt64(index))
        var param_bits = initial_params[index]
        if selection_frozen[index]:
            expected_params.append(param_bits)
            expected_first.append(UInt32(0))
            expected_second.append(UInt32(0))
            continue
        active_blocks[index // _Q8_BLOCK_SIZE] = True
        var elem = _AdamW32Element(
            bitcast[DType.float32](param_bits),
            bitcast[DType.float32](_distinct_gradient_bits(index)),
            Float32(0.0),
            Float32(0.0),
            bitcast[DType.float32](first_betas[Int(cohort)]),
            bitcast[DType.float32](second_betas[Int(cohort)]),
        )
        var updated = _adamw32_values(elem, hyper)
        if not updated.all_intermediates_finite:
            raise Error("reference_element_nonfinite")
        expected_params.append(bitcast[DType.uint32](updated.parameter))
        expected_first.append(bitcast[DType.uint32](updated.first))
        expected_second.append(bitcast[DType.uint32](updated.second))


def _assert_step_variant_outputs(
    configuration: OptimizerConfiguration,
    descriptor: ParameterShapeDescriptor,
    mapping: _DeviceCohortMapping,
    is_q8: Bool,
    initial_params: List[UInt32],
    selection_frozen: List[Bool],
    final_params: List[UInt32],
    state: OptimizerState,
) raises:
    var element_count = len(initial_params)
    var block_count = (element_count + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
    var expected_params = List[UInt32](capacity=element_count)
    var expected_first = List[UInt32](capacity=element_count)
    var expected_second = List[UInt32](capacity=element_count)
    var active_blocks = List[Bool](length=block_count, fill=False)
    _compute_sequential_reference(
        configuration,
        descriptor,
        mapping,
        initial_params,
        selection_frozen,
        state._cohort_ages._first_beta_product_bits,
        state._cohort_ages._second_beta_product_bits,
        expected_params,
        expected_first,
        expected_second,
        active_blocks,
    )
    for index in range(element_count):
        assert_equal(final_params[index], expected_params[index])
    ref moment_state = state._parameter_states[0]
    if not is_q8:
        for index in range(element_count):
            assert_equal(
                moment_state._first_moment._fp32_bits[index],
                expected_first[index],
            )
            assert_equal(
                moment_state._second_moment._fp32_bits[index],
                expected_second[index],
            )
    else:
        _assert_q8_step_blocks(
            expected_first,
            active_blocks,
            OptimizerMomentKind.first,
            UInt8(127),
            moment_state._first_moment._q8_codes,
            moment_state._first_moment._q8_scale_bits,
        )
        _assert_q8_step_blocks(
            expected_second,
            active_blocks,
            OptimizerMomentKind.second,
            UInt8(0),
            moment_state._second_moment._q8_codes,
            moment_state._second_moment._q8_scale_bits,
        )


def _verify_parallel_step_variant(
    model: ModelConfiguration,
    descriptor: ParameterShapeDescriptor,
    mapping: _DeviceCohortMapping,
    is_q8: Bool,
) raises:
    var element_count: Int
    try:
        element_count = Int(descriptor.shape().checked_element_count())
    except error:
        raise Error("shape_failed:" + error.identifier())
    var configuration = _optimizer_configuration(
        "hybrid_blockwise_adamw8bit" if is_q8 else "adamw32"
    )
    var source = _source(model)
    var current = _current(model, source, configuration)
    var gradients = _GradientTable(model, fill_bits=UInt32(0x3DCCCCCD))
    for index in range(element_count):
        gradients._values[index] = UInt64(_distinct_gradient_bits(index))
    var initial_params = List[UInt32](capacity=element_count)
    var selection_frozen = List[Bool](length=element_count, fill=False)
    try:
        for index in range(element_count):
            initial_params.append(
                UInt32(source.parameter_logical_bits_at(0, UInt64(index)))
            )
        var selection = OptimizerFreezeSelection(model, [UInt64(1)])
        for index in range(element_count):
            selection_frozen[index] = selection._is_frozen(
                _cohort_ordinal(mapping, UInt64(index))
            )
    except error:
        raise Error("parallel_step_fixture_failed:" + error.identifier())
    var stepped = _apply_cpu_step(
        model, configuration, source, gradients, current, [UInt64(1)]
    )
    var final_words: List[UInt64]
    try:
        final_words = stepped.source._engine.parameter_storage_bits_at(0)
    except error:
        raise Error("parallel_step_read_failed:" + error.identifier())
    var final_params = List[UInt32](capacity=element_count)
    for index in range(element_count):
        final_params.append(UInt32(final_words[index]))
    _assert_step_variant_outputs(
        configuration,
        descriptor,
        mapping,
        is_q8,
        initial_params,
        selection_frozen,
        final_params,
        stepped.state_and_ledger._optimizer_state,
    )
