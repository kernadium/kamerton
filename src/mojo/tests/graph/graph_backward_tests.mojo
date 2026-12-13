"""BDD tests for one-use complete GRAPH-001 reverse execution on ModelEngine."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.kernels.core.backward_kernels import swiglu_backward_element
from tests.graph.graph_backward_support import (
    _cpu_backward,
    _cpu_backward_refusal,
    _four_class_target,
    _gradient_bits,
    _gradient_name,
    _gradient_shape,
    _parameter_shape,
    _scalar_engine,
)
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _four_class_input,
    _fp32_list,
    _initialize,
    _model,
    _workload,
)
from tests.tensor_view_support import _assert_bits


def test_should_publish_complete_gradients_when_fp32_graph_runs() raises:
    # Given: One scalar biased-MSE graph and its matching forward authority.
    var source = _scalar_engine()
    var workload = _workload()
    var runtime = _cpu_engine[DType.float32](source, workload)
    _ = runtime.execute_forward(
        [Float32(2.0)], "batch-backward", ModelLossInput.mse([Float32(1.5)])
    )
    var expected_names: List[String] = [
        "input_projection.weight",
        "blocks.00000000.normalization_scale",
        "blocks.00000000.up_projection.weight",
        "blocks.00000000.gate_projection.weight",
        "blocks.00000000.down_projection.weight",
        "final_normalization.normalization_scale",
        "output_projection.weight",
        "output_projection.bias",
    ]
    # When: Backward consumes the exact authority through every reverse edge.
    var result = _cpu_backward(runtime, "batch-backward")
    # Then: Every parameter has one finite fp32 gradient in canonical order.
    assert_equal(result.gradient_count(), source.parameter_count())
    assert_equal(
        result.parameter_generation_id, source.parameter_generation_id()
    )
    for parameter_index in range(Int(source.parameter_count())):
        var logical_index = UInt64(parameter_index)
        assert_equal(
            _gradient_name(result, logical_index),
            expected_names[parameter_index],
        )
        _assert_bits(
            _gradient_shape(result, logical_index),
            _parameter_shape(source, logical_index),
        )
        for bits in _gradient_bits(result, logical_index):
            assert_equal(
                UInt32(bits) & UInt32(0x7F800000) != UInt32(0x7F800000),
                True,
            )
    assert_equal(len(result.loss_bits), 1)
    assert_equal(result.compute_dtype, "fp32")
    assert_equal(runtime.has_forward_cache(), False)


def test_should_match_cross_language_kat_when_bf16_classifier_runs() raises:
    # Given: The reviewed two-row bias-free classifier and uint32 class labels.
    var source = _initialize(_model(False, 3))
    var workload = _workload(2, "softmax_cross_entropy")
    var runtime = _cpu_engine[DType.bfloat16](source, workload)
    _ = runtime.execute_forward(
        [Float32(0.25), Float32(-0.5), Float32(0.75), Float32(0.125)],
        "batch:ce",
        ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
    )
    # When: Cross entropy and every graph reverse store execute once.
    var result = _cpu_backward(runtime, "batch:ce")
    # Then: Externally visible stores match the reviewed Julia code points.
    _assert_bits(result.loss_bits, [UInt64(0x3F6EEF99)])
    _assert_bits(
        result.input_gradient_bits,
        [
            UInt64(0x3CCB),
            UInt64(0x3D33),
            UInt64(0xBEA7),
            UInt64(0xBF31),
        ],
    )
    assert_equal(result.compute_dtype, "bf16")
    assert_equal(result.gradient_count(), UInt64(7))
    for parameter_index in range(Int(result.gradient_count())):
        for bits in _gradient_bits(result, UInt64(parameter_index)):
            assert_equal(
                UInt32(bits) & UInt32(0x7F800000) != UInt32(0x7F800000),
                True,
            )


def test_should_store_complete_bf16_gate_gradient_when_graph_composes() raises:
    # Given: The scalar BF16 discriminator inputs for compound SwiGLU reverse.
    var up_projection = List[Scalar[DType.bfloat16]](
        length=1, fill=bitcast[DType.bfloat16](UInt16(0xC07C))
    )
    var gate_projection = List[Scalar[DType.bfloat16]](
        length=1, fill=bitcast[DType.bfloat16](UInt16(0xC080))
    )
    var upstream = List[Scalar[DType.bfloat16]](
        length=1, fill=bitcast[DType.bfloat16](UInt16(0xC06C))
    )
    var up_gradient = List[Scalar[DType.bfloat16]](
        length=1, fill=Scalar[DType.bfloat16](0)
    )
    var gate_gradient = List[Scalar[DType.bfloat16]](
        length=1, fill=Scalar[DType.bfloat16](0)
    )
    # When: The shared kernel composes upstream*up*SiLU'(gate) before its bf16 store.
    swiglu_backward_element[DType.bfloat16](
        0,
        up_projection.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gate_projection.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        upstream.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        up_gradient.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        gate_gradient.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
    )
    # Then: One final RNE store yields -0.765625, not the early-store neighbor.
    assert_equal(bitcast[DType.uint16](gate_gradient[0]), UInt16(0xBF44))


def test_should_match_when_each_target_view_class_is_valid() raises:
    # Given: All four LAYOUT-001 target classes with identical logical values.
    var expected_classes: List[String] = [
        "contiguous_zero_offset_row_major",
        "transposed_or_permuted_zero_offset",
        "offset_contiguous",
        "strided_noncontiguous",
    ]
    var input_values = _fp32_list(_four_class_input(0))
    var workload = _workload(2)
    var baseline_source = _initialize(_model(block_count=2))
    var baseline_runtime = _cpu_engine[DType.bfloat16](
        baseline_source, workload
    )
    _ = baseline_runtime.execute_forward(
        input_values,
        "batch-target",
        ModelLossInput.mse(_fp32_list(_four_class_target(0))),
    )
    var baseline = _cpu_backward(baseline_runtime, "batch-target")
    # When: Independent authorities consume each noncanonical target descriptor.
    for view_case in range(1, len(expected_classes)):
        var target = _four_class_target(view_case)
        assert_equal(
            target.view_class().identifier(), expected_classes[view_case]
        )
        var source = _initialize(_model(block_count=2))
        var runtime = _cpu_engine[DType.bfloat16](source, workload)
        _ = runtime.execute_forward(
            input_values,
            "batch-target",
            ModelLossInput.mse(_fp32_list(target)),
        )
        var result = _cpu_backward(runtime, "batch-target")
        # Then: Logical traversal produces exact canonical loss and gradients.
        _assert_bits(result.loss_bits, baseline.loss_bits)
        _assert_bits(result.input_gradient_bits, baseline.input_gradient_bits)
        assert_equal(result.gradient_count(), baseline.gradient_count())
        for parameter_index in range(Int(result.gradient_count())):
            _assert_bits(
                _gradient_bits(result, UInt64(parameter_index)),
                _gradient_bits(baseline, UInt64(parameter_index)),
            )


def test_should_preserve_then_consume_authority_when_batch_identity_is_checked() raises:
    # Given: One live MSE forward cache bound to "batch-claims".
    var source = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](source, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)], "batch-claims", ModelLossInput.mse([Float32(1.5)])
    )
    # When: A wrong batch identity refuses, then the matching batch consumes, then replays.
    var wrong_batch = _cpu_backward_refusal(runtime, "batch-other")
    assert_equal(wrong_batch[1], "model_engine:stale_or_missing_cache")
    assert_equal(runtime.has_forward_cache(), True)
    var completed = _cpu_backward(runtime, "batch-claims")
    var replay = _cpu_backward_refusal(runtime, "batch-claims")
    # Then: Mismatched batch preserves cache; matching consumes once and replay fails.
    assert_equal(completed.gradient_count(), UInt64(8))
    assert_equal(replay[1], "model_engine:stale_or_missing_cache")
    assert_equal(runtime.has_forward_cache(), False)


def test_should_refuse_invalid_targets_when_cross_entropy_or_mse_fails() raises:
    # Given: A two-class cross-entropy engine and a scalar MSE engine.
    var ce_source = _initialize(_model(False, output_width=2))
    var ce_runtime = _cpu_engine[DType.float32](
        ce_source, _workload(1, "softmax_cross_entropy")
    )
    var mse_source = _scalar_engine()
    var mse_runtime = _cpu_engine[DType.float32](mse_source, _workload())
    var invalid_class_exit = Int32(0)
    var overflow_exit = Int32(0)
    # When: Out-of-range class index and overflowing MSE target are submitted.
    try:
        _ = ce_runtime.execute_forward(
            [Float32(0.25), Float32(-0.5)],
            "batch-class",
            ModelLossInput.cross_entropy([UInt32(2)]),
        )
    except error:
        invalid_class_exit = error.exit_code()
    try:
        _ = mse_runtime.execute_forward(
            [Float32(2.0)],
            "batch-late",
            ModelLossInput.mse([bitcast[DType.float32](UInt32(0x7F7FFFFF))]),
        )
    except error:
        overflow_exit = error.exit_code()
    # Then: Class range fails with usage exit two, overflow with numerical exit three.
    assert_equal(invalid_class_exit, Int32(2))
    assert_equal(overflow_exit, Int32(3))
    assert_equal(ce_runtime.has_forward_cache(), False)
    assert_equal(mse_runtime.has_forward_cache(), False)
    _ = ce_runtime.execute_forward(
        [Float32(0.25), Float32(-0.5)],
        "batch-class",
        ModelLossInput.cross_entropy([UInt32(1)]),
    )
    var completed = _cpu_backward(ce_runtime, "batch-class")
    assert_equal(completed.gradient_count(), UInt64(7))
    assert_equal(ce_runtime.has_forward_cache(), False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
