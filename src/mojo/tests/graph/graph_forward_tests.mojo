"""BDD tests for ModelEngine GRAPH-001 forward execution on CpuComputeBackend."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_engine import ModelEngine, ModelForwardResult
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.engine.model_prediction import ModelPredictionOwner
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _four_class_input,
    _fp32_list,
    _initialize,
    _late_failure_engine,
    _model,
    _prediction_workload,
    _workload,
)
from tests.tensor_view_support import (
    _assert_bits,
    _data_type,
    _fp32_bits,
    _view,
)


def _detached_scalar_result() raises -> ModelForwardResult:
    var source = _initialize(
        _model(
            output_width=1,
            input_width=1,
            model_width=1,
            intermediate_width=1,
        )
    )
    var runtime = _cpu_engine[DType.float32](source, _prediction_workload())
    return runtime.execute_forward(
        [Float32(2.0)], "batch-detached", ModelLossInput.none()
    )


def _forward_refusal[
    dtype: DType
](
    mut runtime: ModelEngine[CpuComputeBackend[dtype]],
    values: List[Float32],
    batch_identity: String,
    loss_input: ModelLossInput,
) -> Tuple[Int32, String]:
    try:
        _ = runtime.execute_forward(values, batch_identity, loss_input)
    except error:
        return (error.exit_code(), error.message())
    return (Int32(0), String("not_refused"))


def test_should_match_engine_kat_when_fp32_graph_runs() raises:
    # Given: One fixed one-row graph and deliberately strided fp32 input view.
    var input_view = _view(
        _fp32_bits([99, 2, 99]),
        [UInt64(1), UInt64(1)],
        [UInt64(2), UInt64(2)],
        1,
        [UInt8(0), UInt8(1)],
        [UInt8(0), UInt8(1)],
        _data_type("fp32"),
    )
    var source = _initialize(
        _model(
            output_width=1,
            input_width=1,
            model_width=1,
            intermediate_width=1,
        )
    )
    var generation = source.parameter_generation_id()
    var runtime = _cpu_engine[DType.float32](source, _prediction_workload())
    var values = _fp32_list(input_view)
    # When: Every projection, activation, residual, and output bias executes.
    var result = runtime.execute_forward(
        values, "batch-1", ModelLossInput.none()
    )
    # Then: Exact engine bits and live forward cache are retained.
    _assert_bits(result.output_bits, [UInt64(0xBF7AC21D)])
    assert_equal(result.storage_dtype, "fp32")
    assert_equal(result.parameter_generation_id, generation)
    assert_equal(result.batch_identity, "batch-1")
    assert_equal(runtime.has_forward_cache(), True)


def test_should_match_engine_when_prediction_owner_runs_without_cache() raises:
    # Given: Identical models for FP32 and BF16 prediction vs cached forward.
    var model = _model(False, 3)
    var source = _initialize(model)
    var values = _fp32_list(_four_class_input(0))
    var train_workload = _workload(2)
    var pred_workload = _prediction_workload(2)
    var mse_targets: List[Float32] = [
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
        Float32(0.0),
    ]
    # When: Both ModelEngine and cache-free ModelPredictionOwner evaluate twice.
    var fp32_engine = _cpu_engine[DType.float32](source, train_workload)
    var fp32_expected = fp32_engine.execute_forward(
        values, "batch-output", ModelLossInput.mse(mse_targets.copy())
    )
    var fp32_owner = ModelPredictionOwner(
        CpuComputeBackend[DType.float32](model, pred_workload),
        source,
        pred_workload,
    )
    var bf16_engine = _cpu_engine[DType.bfloat16](source, train_workload)
    var bf16_expected = bf16_engine.execute_forward(
        values, "batch-output", ModelLossInput.mse(mse_targets.copy())
    )
    var bf16_owner = ModelPredictionOwner(
        CpuComputeBackend[DType.bfloat16](model, pred_workload),
        source,
        pred_workload,
    )
    # Then: Prediction outputs match ModelEngine bit-for-bit across repeats.
    _assert_bits(
        fp32_owner.predict_bits(values, "pred-1"), fp32_expected.output_bits
    )
    _assert_bits(
        fp32_owner.predict_bits(values, "pred-2"), fp32_expected.output_bits
    )
    _assert_bits(
        bf16_owner.predict_bits(values, "pred-1"), bf16_expected.output_bits
    )
    assert_equal(fp32_owner.completed_forward_count(), UInt64(2))
    assert_equal(bf16_owner.completed_forward_count(), UInt64(1))


def test_should_match_cross_language_kat_when_bf16_graph_runs() raises:
    # Given: The reviewed two-row bias-free classifier source values.
    var source = _initialize(_model(False, 3))
    var workload = _prediction_workload(2)
    var runtime = _cpu_engine[DType.bfloat16](source, workload)
    # When: Source and parameters round in before the exact bf16 graph route.
    var result = runtime.execute_forward(
        [Float32(0.25), Float32(-0.5), Float32(0.75), Float32(0.125)],
        "batch:ce",
        ModelLossInput.none(),
    )
    # Then: Every final store matches the reviewed Julia bfloat16 code points.
    _assert_bits(
        result.output_bits,
        [
            UInt64(0x3E08),
            UInt64(0xBED7),
            UInt64(0xBF2D),
            UInt64(0xBE4A),
            UInt64(0xBF40),
            UInt64(0xBF08),
        ],
    )
    assert_equal(result.storage_dtype, "bf16")
    assert_equal(runtime.has_forward_cache(), True)


def test_should_execute_same_graph_when_each_input_view_class_is_valid() raises:
    # Given: All four LAYOUT-001 view classes with identical logical values.
    var expected_classes: List[String] = [
        "contiguous_zero_offset_row_major",
        "transposed_or_permuted_zero_offset",
        "offset_contiguous",
        "strided_noncontiguous",
    ]
    var expected_bits = List[UInt64]()
    # When: Each logical view unpacks into an independent ModelEngine.
    for view_case in range(len(expected_classes)):
        var input_view = _four_class_input(view_case)
        assert_equal(
            input_view.view_class().identifier(), expected_classes[view_case]
        )
        var source = _initialize(_model(False, 3))
        var runtime = _cpu_engine[DType.float32](
            source, _prediction_workload(2)
        )
        var result = runtime.execute_forward(
            _fp32_list(input_view),
            "batch-views",
            ModelLossInput.none(),
        )
        # Then: Direct logical traversal produces one identical canonical output.
        if view_case == 0:
            expected_bits = result.output_bits.copy()
        else:
            _assert_bits(result.output_bits, expected_bits)


def test_should_publish_nothing_when_preflight_or_execution_refuses() raises:
    # Given: Independent engines for shape, batch, non-finite input, and late overflow.
    var source = _initialize(_model())
    var workload = _prediction_workload()
    var runtime_shape = _cpu_engine[DType.float32](source, workload)
    var runtime_batch = _cpu_engine[DType.float32](source, workload)
    var runtime_finite = _cpu_engine[DType.float32](source, workload)
    var runtime_late = _cpu_engine[DType.float32](
        _late_failure_engine(), workload
    )
    var nan_value = bitcast[DType.float32](UInt32(0x7FC00000))
    # When: Every independent refusal route is attempted.
    var shape_refusal = _forward_refusal(
        runtime_shape, [Float32(0.25)], "batch-shape", ModelLossInput.none()
    )
    var batch_refusal = _forward_refusal(
        runtime_batch,
        [Float32(0.25), Float32(-0.5)],
        "bad batch",
        ModelLossInput.none(),
    )
    var finite_refusal = _forward_refusal(
        runtime_finite,
        [nan_value, Float32(-0.5)],
        "batch-finite",
        ModelLossInput.none(),
    )
    var late_refusal = _forward_refusal(
        runtime_late,
        [Float32(1.0)],
        "batch-late-finite",
        ModelLossInput.none(),
    )
    # Then: Usage exit two and numerical exit three escape with no retained cache.
    assert_equal(shape_refusal[0], Int32(2))
    assert_equal(batch_refusal[0], Int32(2))
    assert_equal(finite_refusal[0], Int32(3))
    assert_equal(late_refusal[0], Int32(3))
    assert_equal(runtime_shape.has_forward_cache(), False)
    assert_equal(runtime_batch.has_forward_cache(), False)
    assert_equal(runtime_finite.has_forward_cache(), False)
    assert_equal(runtime_late.has_forward_cache(), False)


def test_should_refuse_before_forward_execution_when_loss_input_mismatches_workload() raises:
    # Given: Independent engines configured with and without a loss identity.
    var source = _initialize(_model())
    var configured = _cpu_engine[DType.float32](source, _workload())
    var null_mse = _cpu_engine[DType.float32](source, _prediction_workload())
    var null_ce = _cpu_engine[DType.float32](source, _prediction_workload())
    var values: List[Float32] = [Float32(0.25), Float32(-0.5)]
    # When: Configured loss omits targets or null-loss workloads receive targets.
    var omitted = _forward_refusal(
        configured, values, "loss-required", ModelLossInput.none()
    )
    var unexpected_mse = _forward_refusal(
        null_mse,
        values,
        "null-loss-mse",
        ModelLossInput.mse([Float32(0.0), Float32(0.0)]),
    )
    var unexpected_ce = _forward_refusal(
        null_ce,
        values,
        "null-loss-ce",
        ModelLossInput.cross_entropy([UInt32(0)]),
    )
    # Then: Preflight usage refusal fails closed before publishing any forward cache.
    assert_equal(omitted[0], Int32(2))
    assert_equal(omitted[1], "model_engine:prediction_only_requires_null_loss")
    assert_equal(unexpected_mse[0], Int32(2))
    assert_equal(unexpected_mse[1], "model_engine:loss_kind_mismatch")
    assert_equal(unexpected_ce[0], Int32(2))
    assert_equal(unexpected_ce[1], "model_engine:loss_kind_mismatch")
    assert_equal(configured.has_forward_cache(), False)
    assert_equal(null_mse.has_forward_cache(), False)
    assert_equal(null_ce.has_forward_cache(), False)


def test_should_preserve_first_authority_when_forward_is_replayed() raises:
    # Given: One engine with a completed two-block forward authority.
    var source = _initialize(_model(block_count=2))
    var runtime = _cpu_engine[DType.float32](source, _prediction_workload())
    var first = runtime.execute_forward(
        [Float32(0.25), Float32(-0.5)], "batch-first", ModelLossInput.none()
    )
    var first_bits = first.output_bits.copy()
    # When: A second forward presents even a malformed input and different batch.
    var refusal = _forward_refusal(
        runtime, [Float32(1.0)], "batch-second", ModelLossInput.none()
    )
    # Then: Outstanding-authority precedence and the first result remain exact.
    assert_equal(refusal[1], "model_engine:stale_or_missing_cache")
    _assert_bits(first.output_bits, first_bits)
    assert_equal(runtime.has_forward_cache(), True)


def test_should_retain_prediction_when_engine_owner_leaves_scope() raises:
    # Given: A complete scalar forward whose engine owner is local to a helper.
    # When: Only the public result escapes that engine's lifetime.
    var result = _detached_scalar_result()
    # Then: The materialized output bits remain readable and identical.
    _assert_bits(result.output_bits, [UInt64(0xBF7AC21D)])
    assert_equal(result.batch_identity, "batch-detached")


def test_should_preserve_prediction_when_only_loss_selection_changes() raises:
    # Given: Equal model/seed owners and equal batches with and without loss selection.
    var prediction = _prediction_workload()
    var model = _model()
    var prediction_source = _initialize(model, 1)
    var training_source = _initialize(model, 1)
    var prediction_runtime = _cpu_engine[DType.float32](
        prediction_source, prediction
    )
    var training_runtime = _cpu_engine[DType.float32](
        training_source, _workload()
    )
    var values: List[Float32] = [Float32(0.25), Float32(-0.5)]
    # When: Both engines consume their explicit workload.
    var predicted = prediction_runtime.execute_forward(
        values, "prediction", ModelLossInput.none()
    )
    var training = training_runtime.execute_forward(
        values, "training", ModelLossInput.mse([Float32(0.0), Float32(0.0)])
    )
    # Then: Loss choice does not alter model parameters or prediction arithmetic.
    _assert_bits(predicted.output_bits, training.output_bits)
    assert_equal(
        prediction_source.parameter_generation_id(),
        training_source.parameter_generation_id(),
    )
    assert_equal(prediction_source.parameter_seed(), UInt64(1))
    assert_equal(prediction.has_loss_identity(), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
