"""Reusable prediction lifetime, fresh work, and generation invalidation controls."""

from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.configuration import (
    LossIdentity,
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    WorkloadConfiguration,
    plan_parameter_shapes,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.engine.model_prediction import ModelPredictionOwner
from kamerton_mojo.engine.parameter_registry import (
    ParameterRegistry,
    ParameterRegistryEntry,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _workload,
)
from tests.ordinary.ordinary_forward_tests import _inputs, _request


def _prediction_workload() raises -> WorkloadConfiguration:
    try:
        return WorkloadConfiguration(1, Optional[LossIdentity]())
    except _:
        raise Error("prediction_workload_fixture_invalid")


def _cpu_owner[
    dtype: DType
](
    source: InitializedEngine, workload: WorkloadConfiguration
) raises -> ModelPredictionOwner[CpuComputeBackend[dtype]]:
    var backend = CpuComputeBackend[dtype](
        source.model_configuration(), workload
    )
    try:
        return ModelPredictionOwner(backend^, source, workload)
    except error:
        raise Error("prediction_owner_fixture_refused:" + error.message())


def _predict_view[
    dtype: DType
](
    mut owner: ModelPredictionOwner[CpuComputeBackend[dtype]],
    values: List[Float32],
    identity: String,
) raises -> TensorView:
    try:
        return owner.predict_view(values, identity)
    except error:
        raise Error("prediction_fixture_refused:" + error.message())


def _exercise_reuse[dtype: DType](dtype_name: String) raises:
    var model = _model(
        input_width=1, model_width=1, intermediate_width=1, output_width=1
    )
    var source = _initialize(model)
    var control = _initialize(model)
    var workload = _prediction_workload()
    var first_vals: List[Float32] = [Float32(2.0)]
    var second_vals: List[Float32] = [Float32(-0.5)]
    var owner = _cpu_owner[dtype](source, workload)
    for ordinal in range(6):
        ref values = first_vals if ordinal % 2 == 0 else second_vals
        var control_engine = _cpu_engine[dtype](control, workload)
        var expected = control_engine.execute_forward(
            values, "independent-ordinary", ModelLossInput.none()
        )
        var actual = _predict_view(owner, values, "resident-" + String(ordinal))
        assert_equal(actual.storage_bits(), expected.output_bits, dtype_name)
        assert_equal(
            owner.completed_forward_count(), UInt64(ordinal + 1), dtype_name
        )
        assert_equal(owner.compute_preparation_count(), UInt64(1), dtype_name)


def test_should_reuse_prepared_fp32_weights_when_distinct_inputs_cycle() raises:
    # Given: Two distinct FP32 inputs and a library-owned loaded model.
    # When: Six predictions cycle through those values.
    _exercise_reuse[DType.float32]("fp32")
    # Then: Every result matches ordinary work and preparation occurs once.


def test_should_reuse_prepared_bf16_weights_when_distinct_inputs_cycle() raises:
    # Given: Two distinct inputs and logical BF16 compute in CPU UInt64 storage.
    # When: Six predictions cycle through the public owner.
    _exercise_reuse[DType.bfloat16]("bf16")
    # Then: All stores match ordinary BF16 and preparation occurs once.


def _multi_block_prediction_workload() raises -> WorkloadConfiguration:
    try:
        return WorkloadConfiguration(3, Optional[LossIdentity]())
    except _:
        raise Error("batch_prediction_workload_fixture_invalid")


def _multi_block_input_values() -> List[Float32]:
    return [
        Float32(0.5),
        Float32(-1.25),
        Float32(2.0),
        Float32(0.75),
        Float32(1.5),
        Float32(-0.25),
        Float32(-2.0),
        Float32(0.125),
        Float32(1.0),
    ]


def _multi_block_model(output_bias: Bool) raises -> ModelConfiguration:
    return _model(
        output_bias=output_bias,
        output_width=2,
        block_count=2,
        input_width=3,
        model_width=4,
        intermediate_width=5,
    )


def _exercise_model_prediction[
    dtype: DType
](dtype_name: String, output_bias: Bool) raises:
    var model = _multi_block_model(output_bias)
    var source = _initialize(model, 0x789)
    var control = _initialize(model, 0x789)
    var workload = _multi_block_prediction_workload()
    var values = _multi_block_input_values()
    var control_engine = _cpu_engine[dtype](control, workload)
    var expected = control_engine.execute_forward(
        values, "expected", ModelLossInput.none()
    )
    var owner = _cpu_owner[dtype](source, workload)
    for ordinal in range(3):
        var actual = _predict_view(owner, values, "pred-" + String(ordinal))
        assert_equal(actual.storage_bits(), expected.output_bits, dtype_name)
        assert_equal(owner.completed_forward_count(), UInt64(ordinal + 1))
        assert_equal(owner.compute_preparation_count(), UInt64(1))


def test_should_match_ordinary_forward_when_weights_have_no_bias() raises:
    # Given: A two-block model without output bias and a batch of three rows.
    # When: The owner predicts repeatedly with weights and scratch prepared at load.
    _exercise_model_prediction[DType.float32]("fp32", False)
    _exercise_model_prediction[DType.bfloat16]("bf16", False)
    # Then: Every output word equals ordinary forward work in both formats.


def test_should_match_ordinary_forward_when_weights_have_bias() raises:
    # Given: A two-block model with output bias and a batch of three rows.
    # When: The owner predicts repeatedly with weights, bias and scratch prepared at load.
    _exercise_model_prediction[DType.float32]("fp32", True)
    _exercise_model_prediction[DType.bfloat16]("bf16", True)
    # Then: Every output word equals ordinary forward work in both formats.


def test_should_leave_completed_count_unchanged_when_input_shape_is_invalid() raises:
    # Given: A prepared owner and an input with the wrong width.
    var engine = _initialize(
        _model(
            input_width=1, model_width=1, intermediate_width=1, output_width=1
        )
    )
    var owner = _cpu_owner[DType.bfloat16](engine, _prediction_workload())
    var refused = False
    # When: The prediction owner admission rejects that request.
    try:
        _ = owner.predict_bits([Float32(1.0), Float32(2.0)], "invalid")
    except error:
        refused = (
            error.exit_code() == Int32(2)
            and error.message() == "model_prediction:input_count_mismatch"
        )
    # Then: No prediction is counted and no re-preparation occurred.
    assert_equal(refused, True)
    assert_equal(owner.completed_forward_count(), UInt64(0))
    assert_equal(owner.compute_preparation_count(), UInt64(1))


def test_should_reject_prediction_owner_when_workload_has_training_loss() raises:
    # Given: A training workload is not a weights-only prediction configuration.
    var engine = _initialize(_model())
    var workload = _workload()
    var backend = CpuComputeBackend[DType.bfloat16](
        engine.model_configuration(), workload
    )
    var refused = False
    # When: ModelPredictionOwner receives a loss-bearing workload.
    try:
        _ = ModelPredictionOwner(backend^, engine, workload)
    except error:
        refused = error.message() == "model_prediction:requires_weights_only"
    # Then: The owner refuses instead of silently substituting a prediction workload.
    assert_equal(refused, True)


def test_should_reject_foreign_routes_when_cpu_target_would_substitute_execution() raises:
    # Given: A different backend, provider, or device label requested on CPU target.
    var inputs = _inputs(False)
    for field in [String("backend"), "provider", "device"]:
        var request = _request(False, "bf16", inputs)
        if field == "backend":
            request._requested_execution._route._backend_id = "gpu_max"
        elif field == "provider":
            request._requested_execution._route._provider_id = (
                "foreign_provider"
            )
        else:
            request._requested_execution._route._device_id = "foreign_device"
        var refused = False
        # When: The forward runner admits the foreign route against CPU target.
        try:
            ExecutionTarget.cpu().admit_route(request)
        except error:
            refused = error.is_unimplemented()
        # Then: Foreign routes are refused instead of silently falling back to CPU.
        assert_equal(refused, True, field)


def test_should_adopt_and_invalidate_when_generic_model_prediction_changes_generation() raises:
    # Given: Two distinct parameter generations and a mismatched geometry model.
    var model = _model(
        input_width=2, model_width=2, intermediate_width=2, output_width=2
    )
    var first = _initialize(model, 0x111)
    var second = _initialize(model, 0x222)
    var mismatched = _initialize(
        _model(
            input_width=2, model_width=3, intermediate_width=2, output_width=2
        ),
        0x333,
    )
    var workload = _prediction_workload()
    var owner = _cpu_owner[DType.bfloat16](first, workload)
    var values: List[Float32] = [Float32(1.0), Float32(-0.5)]
    var before_bits = owner.predict_bits(values, "before")
    # When: Non-finite input is rejected, mismatched adopt fails, and valid adopt succeeds.
    var non_finite_code = Int32(0)
    var nan_value = bitcast[DType.float32](UInt32(0x7FC00000))
    try:
        _ = owner.predict_bits([nan_value, Float32(0.0)], "nan-in")
    except error:
        non_finite_code = error.exit_code()
    var mismatch_refused = False
    try:
        owner.adopt(mismatched)
    except error:
        mismatch_refused = error.message() == "model_prediction:model_mismatch"
    var unchanged_bits = owner.predict_bits(values, "unchanged")
    owner.adopt(second)
    var after_bits = owner.predict_bits(values, "after")
    # Then: Non-finite exits 3, mismatched adopt preserves state, valid adopt refreshes weights.
    assert_equal(non_finite_code, Int32(3))
    assert_equal(mismatch_refused, True)
    assert_equal(unchanged_bits, before_bits)
    assert_equal(after_bits != before_bits, True)
    assert_equal(owner.compute_preparation_count(), UInt64(2))
    assert_equal(owner.completed_forward_count(), UInt64(3))


def _swap_first_two_entries(
    model: ModelConfiguration,
) raises -> InitializedEngine:
    var original = _initialize(model, 0x123)
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("reordered_inventory_plan_failed")
    var entries = List[ParameterRegistryEntry]()
    for position in range(Int(plan.descriptor_count())):
        var picked = 1 if position == 0 else (0 if position == 1 else position)
        var desc: ParameterShapeDescriptor
        try:
            desc = plan.descriptor_at(Int64(picked))
        except _:
            raise Error("reordered_inventory_plan_failed")
        try:
            var view = original._retained_parameter_view_at(UInt64(picked))
            entries.append(ParameterRegistryEntry(desc^, view^))
        except _:
            raise Error("reordered_inventory_entry_failed")
    try:
        var registry = ParameterRegistry(entries^)
        return InitializedEngine(
            model, original._initialization_input, registry^
        )
    except _:
        raise Error("reordered_inventory_fixture_failed")


def test_should_refuse_reordered_parameter_inventory_when_cpu_owners_load() raises:
    # Given: An InitializedEngine whose first two valid canonical entries are swapped.
    var model = _model()
    var reordered = _swap_first_two_entries(model)
    var workload = _workload()
    var pred_workload = _prediction_workload()
    var engine_msg = String("")
    var prediction_msg = String("")
    # When: Both ModelEngine and ModelPredictionOwner load the reordered source.
    try:
        var backend = CpuComputeBackend[DType.float32](model, workload)
        _ = ModelEngine[CpuComputeBackend[DType.float32]](
            backend^, reordered, workload
        )
    except error:
        engine_msg = error.message()
    try:
        var backend = CpuComputeBackend[DType.float32](model, pred_workload)
        _ = ModelPredictionOwner[CpuComputeBackend[DType.float32]](
            backend^, reordered, pred_workload
        )
    except error:
        prediction_msg = error.message()
    # Then: Both owners fail closed before upload with inventory mismatch.
    assert_equal(engine_msg, "model_parameters:parameter_inventory_mismatch")
    assert_equal(
        prediction_msg, "model_parameters:parameter_inventory_mismatch"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
