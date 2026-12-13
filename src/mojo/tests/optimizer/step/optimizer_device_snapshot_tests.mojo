"""Synthetic host snapshot-port controls; not physical/authenticated GPU proof."""

from std.collections import List
from std.testing import assert_equal, TestSuite
from kamerton_mojo.configuration import (
    ConfigurationError,
    ModelConfiguration,
    OptimizerVariant,
    ParameterShapeDescriptor,
    ParameterShapePlan,
)
from kamerton_mojo.optimizer.cohort_mapping import (
    _DeviceCohortMapping,
    _device_cohort_mapping,
)
from kamerton_mojo.optimizer.state import (
    OptimizerState,
    OptimizerMomentKind,
    OptimizerMomentStorageKind,
    OptimizerMomentStorage,
    OptimizerParameterMomentState,
    UpdateCohortAgeState,
)
from kamerton_mojo.optimizer.device.device_snapshot_port import (
    _OptimizerDeviceMomentSnapshot,
    _OptimizerDeviceSnapshotReceipt,
    _device_snapshot_request,
    _adopt_device_snapshot,
)


def _word(value: UInt32) -> List[UInt32]:
    return [value]


def _byte(value: UInt8) -> List[UInt8]:
    return [value]


def _synthetic_state_unwrapped() raises ConfigurationError -> OptimizerState:
    var model = ModelConfiguration(1, 1, 1, 1, 1, False, 0.000001)
    var plan = ParameterShapePlan(model)
    var parameters = List[OptimizerParameterMomentState]()
    for index in range(2):
        var kind = (
            OptimizerMomentStorageKind.fp32 if index
            == 0 else OptimizerMomentStorageKind.blockwise_q8
        )
        var first = OptimizerMomentStorage(
            kind,
            OptimizerMomentKind.first,
            _word(0),
            _byte(0),
            _word(0),
        )
        var second = OptimizerMomentStorage(
            kind,
            OptimizerMomentKind.second,
            _word(0),
            _byte(0),
            _word(0),
        )
        parameters.append(
            OptimizerParameterMomentState(
                plan.descriptor_at(Int64(index)), first^, second^
            )
        )
    var ages = UpdateCohortAgeState(_word(0x3F800000), _word(0x3F800000), 0)
    return OptimizerState(
        OptimizerVariant.from_identifier("hybrid_blockwise_adamw8bit"),
        parameters^,
        ages^,
        "synthetic-host-unit-not-authenticated",
    )


def _synthetic_state() raises -> OptimizerState:
    try:
        return _synthetic_state_unwrapped()
    except error:
        raise Error("synthetic_fixture:" + error.identifier())


def _synthetic_receipt() -> _OptimizerDeviceSnapshotReceipt:
    var moments = List[_OptimizerDeviceMomentSnapshot]()
    moments.append(
        _OptimizerDeviceMomentSnapshot(
            _word(11),
            _word(12),
            List[UInt8](),
            List[UInt8](),
            List[UInt32](),
            List[UInt32](),
        )
    )
    moments.append(
        _OptimizerDeviceMomentSnapshot(
            List[UInt32](),
            List[UInt32](),
            _byte(21),
            _byte(22),
            _word(23),
            _word(24),
        )
    )
    return _OptimizerDeviceSnapshotReceipt(moments^, _word(31), _word(32), 7)


def test_should_transfer_all_raw_values_when_adopting_synthetic_snapshot() raises:
    # Given: Two synthetic parameters exercise both admitted transport shapes.
    var state = _synthetic_state()
    var request = _device_snapshot_request(state)
    var receipt = _synthetic_receipt()
    assert_equal(request.parameters[0].fp32, True)
    assert_equal(request.parameters[1].fp32, False)
    assert_equal(
        request.parameters[0].canonical_name,
        state._parameter_states[0].canonical_name(),
    )
    assert_equal(
        request.parameters[1].canonical_name,
        state._parameter_states[1].canonical_name(),
    )
    # When: Optimizer ownership adopts the adapter's raw value receipt.
    _adopt_device_snapshot(state, request, receipt^)
    # Then: Both moment representations, products and count are unchanged bits.
    ref first = state._parameter_states[0]
    ref second = state._parameter_states[1]
    assert_equal(first._first_moment._fp32_bits[0], UInt32(11))
    assert_equal(first._second_moment._fp32_bits[0], UInt32(12))
    assert_equal(second._first_moment._q8_codes[0], UInt8(21))
    assert_equal(second._second_moment._q8_codes[0], UInt8(22))
    assert_equal(second._first_moment._q8_scale_bits[0], UInt32(23))
    assert_equal(second._second_moment._q8_scale_bits[0], UInt32(24))
    assert_equal(state._cohort_ages._first_beta_product_bits[0], UInt32(31))
    assert_equal(state._cohort_ages._second_beta_product_bits[0], UInt32(32))
    assert_equal(state.update_count(), UInt64(7))
    assert_equal(
        state.parameter_generation_id(), "synthetic-host-unit-not-authenticated"
    )


def _assert_refusal_without_mutation(fault: UInt8, expected: String) raises:
    var state = _synthetic_state()
    var request = _device_snapshot_request(state)
    var receipt = _synthetic_receipt()
    if fault == 0:
        _ = request.parameters.pop()
    elif fault == 1:
        _ = receipt.moments.pop()
    elif fault == 2:
        request.parameters[1].canonical_name = "wrong-name"
    else:
        request.parameters[1].fp32 = True
    var reason = "accepted"
    try:
        _adopt_device_snapshot(state, request, receipt^)
    except error:
        reason = String(error)
    assert_equal(reason, expected)
    assert_equal(
        state._parameter_states[0]._first_moment._fp32_bits[0], UInt32(0)
    )
    assert_equal(
        state._parameter_states[1]._first_moment._q8_codes[0], UInt8(0)
    )
    assert_equal(
        state._cohort_ages._first_beta_product_bits[0], UInt32(0x3F800000)
    )
    assert_equal(state.update_count(), UInt64(0))


def test_should_preserve_state_when_request_parameter_is_missing() raises:
    # Given: Synthetic state, request and raw receipt.
    # When: One requested parameter is removed.
    _assert_refusal_without_mutation(
        0, "max_gpu_checkpoint:moment_inventory_refused"
    )
    # Then: The inventory reason fired and no logical state was adopted.


def test_should_preserve_state_when_receipt_parameter_is_missing() raises:
    # Given: Synthetic state, request and raw receipt.
    # When: One captured parameter is removed.
    _assert_refusal_without_mutation(
        1, "max_gpu_checkpoint:moment_inventory_refused"
    )
    # Then: The inventory reason fired and no logical state was adopted.


def test_should_preserve_state_when_late_parameter_name_is_wrong() raises:
    # Given: Synthetic state, request and raw receipt.
    # When: The second requested name does not match logical ownership.
    _assert_refusal_without_mutation(
        2, "max_gpu_checkpoint:moment_name_refused"
    )
    # Then: The name reason fired before the first parameter was adopted.


def test_should_preserve_state_when_late_storage_kind_is_wrong() raises:
    # Given: Synthetic state, request and raw receipt.
    # When: The second request falsely describes FP32 rather than q8 storage.
    _assert_refusal_without_mutation(
        3, "max_gpu_checkpoint:moment_storage_refused"
    )
    # Then: The storage reason fired before the first parameter was adopted.


def _cohort_plan() raises -> Tuple[ModelConfiguration, ParameterShapePlan]:
    try:
        var model = ModelConfiguration(2, 4, 6, 1, 3, True, 0.000001)
        return (model, ParameterShapePlan(model))
    except error:
        raise Error("cohort_plan_fixture:" + error.identifier())


def _cohort_descriptor(
    plan: ParameterShapePlan, index: Int64
) raises -> ParameterShapeDescriptor:
    try:
        return plan.descriptor_at(index)
    except error:
        raise Error("cohort_descriptor_fixture:" + error.identifier())


def _mapped_cohort(
    model: ModelConfiguration, descriptor: ParameterShapeDescriptor
) raises -> _DeviceCohortMapping:
    try:
        return _device_cohort_mapping(model, descriptor)
    except error:
        raise Error("cohort_mapping_refusal:" + error.identifier())


def test_should_return_named_cohort_geometry_when_mapping_device_roles() raises:
    # Given: A single-block biased model spanning vector, row, and column roles.
    var fixture = _cohort_plan()
    var model = fixture[0]
    var plan = fixture[1]
    # When: Device cohort mappings are derived for each distinct role geometry.
    var input_weight = _mapped_cohort(model, _cohort_descriptor(plan, 0))
    var block_norm = _mapped_cohort(model, _cohort_descriptor(plan, 1))
    var up_weight = _mapped_cohort(model, _cohort_descriptor(plan, 2))
    var down_weight = _mapped_cohort(model, _cohort_descriptor(plan, 4))
    var output_bias = _mapped_cohort(model, _cohort_descriptor(plan, 7))
    # Then: Named fields carry exact base ordinals, strides, and mapping modes.
    assert_equal(input_weight == _DeviceCohortMapping(0, 2, 1), True)
    assert_equal(input_weight.cohort_base, 0)
    assert_equal(input_weight.cohort_stride, 2)
    assert_equal(input_weight.cohort_mapping, 1)
    assert_equal(block_norm == _DeviceCohortMapping(4, 1, 0), True)
    assert_equal(up_weight == _DeviceCohortMapping(8, 4, 1), True)
    assert_equal(down_weight.cohort_base, 8)
    assert_equal(down_weight.cohort_stride, 6)
    assert_equal(down_weight.cohort_mapping, 2)
    assert_equal(output_bias == _DeviceCohortMapping(18, 1, 0), True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
