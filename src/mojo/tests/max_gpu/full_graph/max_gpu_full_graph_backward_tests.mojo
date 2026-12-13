"""Physical BDD tests for cache-consuming resident GRAPH-001 reverse."""

from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    max_gpu_device_identity,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelLossInput,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_backward_support import (
    _assert_current_gradient_storage,
    _assert_fp32_result,
    _assert_matches_replica,
    _bfloat16_cross_entropy_gradient_bits,
    _fused_gate_gradient_bits,
    _mse_gpu_engine,
)
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _bfloat16_scale_source,
    _gpu_engine,
    _input_values,
    _mse_target_values,
)
from tests.tensor_view_support import _assert_bits


def test_should_match_complete_biased_mse_reverse_and_consume_once_when_reversing_the_complete_biased_mse_cache() raises:
    # Given: A complete two-block MSE cache and a same-route replica.
    var model = _model(block_count=2, output_width=3)
    var gpu = _mse_gpu_engine[DType.float32](model)
    _ = gpu.execute_forward(
        _input_values(),
        "gpu-mse-backward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var mismatch_refused = False
    # When: A wrong identity precedes the exact one-shot resident reverse.
    try:
        _ = gpu.execute_backward("wrong-batch")
    except _:
        mismatch_refused = True
    assert_equal(mismatch_refused, True)
    assert_equal(gpu.has_forward_cache(), True)
    var result = gpu.execute_backward("gpu-mse-backward")
    var replica_engine = _mse_gpu_engine[DType.float32](model)
    _ = replica_engine.execute_forward(
        _input_values(),
        "gpu-mse-backward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_backward("gpu-mse-backward")
    # Then: Stores repeat bitwise and replay refuses; accuracy is NoEvidence.
    _assert_matches_replica(result, replica)
    _assert_fp32_result(gpu, result, gpu.parameter_generation_id())
    _assert_current_gradient_storage(result, model, UInt64(2), False)
    assert_equal(result.loss_identity, "mean_squared_error")
    assert_equal(result.batch_identity, "gpu-mse-backward")
    assert_equal(result.gradient_count(), UInt64(12))
    assert_equal(gpu.has_forward_cache(), False)
    var replay_refused = False
    try:
        _ = gpu.execute_backward("gpu-mse-backward")
    except _:
        replay_refused = True
    assert_equal(replay_refused, True)


def test_should_execute_complete_bfloat16_reverse_and_consume_once_when_reversing_the_complete_bfloat16_mse_cache() raises:
    # Given: An ordinary biased-MSE bf16 graph and a same-generation replica.
    var model = _model(block_count=2, output_width=3)
    var source = _bfloat16_scale_source(model)
    var gpu = _gpu_engine[DType.bfloat16](source, _workload(2))
    _ = gpu.execute_forward(
        _input_values(),
        "gpu-bf16-mse-backward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var mismatch_refused = False
    # When: A foreign identity precedes the matching one-shot reverse.
    try:
        _ = gpu.execute_backward("wrong-batch")
    except _:
        mismatch_refused = True
    assert_equal(mismatch_refused, True)
    assert_equal(gpu.has_forward_cache(), True)
    var result = gpu.execute_backward("gpu-bf16-mse-backward")
    var replica_source = _bfloat16_scale_source(model)
    var replica_engine = _gpu_engine[DType.bfloat16](
        replica_source, _workload(2)
    )
    _ = replica_engine.execute_forward(
        _input_values(),
        "gpu-bf16-mse-backward",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_backward("gpu-bf16-mse-backward")
    # Then: Every declared store repeats and the matching cache is terminal.
    _assert_matches_replica(result, replica)
    _assert_current_gradient_storage(result, model, UInt64(2), True)
    assert_equal(result.loss_identity, "mean_squared_error")
    assert_equal(result.batch_identity, "gpu-bf16-mse-backward")
    assert_equal(result.gradient_count(), UInt64(12))
    assert_equal(result.parameter_generation_id, gpu.parameter_generation_id())
    var identity = max_gpu_device_identity(gpu._backend)
    assert_equal(identity[0], "hip")
    assert_equal(identity[1].byte_length() > 0, True)
    assert_equal(result.compute_dtype, "bf16")
    for bits in result.input_gradient_bits:
        assert_equal(UInt16(bits) & UInt16(0x7F80) != UInt16(0x7F80), True)
    for parameter_index in range(Int(result.gradient_count())):
        for bits in result.gradients[parameter_index].storage_bits:
            assert_equal(
                UInt32(bits) & UInt32(0x7F800000) != UInt32(0x7F800000), True
            )
    assert_equal(gpu.has_forward_cache(), False)
    var replay_refused = False
    try:
        _ = gpu.execute_backward("gpu-bf16-mse-backward")
    except _:
        replay_refused = True
    assert_equal(replay_refused, True)


def test_should_round_direct_bfloat16_gate_gradient_only_at_store_when_evaluating_the_fused_gate_reverse() raises:
    # Given: The retained discriminator separating direct and extra-store routes.
    # When: The exact production fused gate kernel executes on the HIP device.
    var observed = _fused_gate_gradient_bits()
    # Then: upstream*up*SiLU'(raw) rounds once to 0xbf44, not 0xbf43.
    _assert_bits(observed, [UInt64(0xBF44)])


def test_should_store_exact_bfloat16_cross_entropy_gradient_once_when_evaluating_the_probability_minus_target_reverse() raises:
    # Given: A retained non-half fp32 probability, class zero, and unit upstream.
    # When: The production resident CE derivative writes its only bf16 store.
    var observed = _bfloat16_cross_entropy_gradient_bits()
    # Then: Store occurs after subtract; pre-rounding would produce 0xbecc.
    _assert_bits(observed, [UInt64(0xBECD), UInt64(0x3ECD)])


def test_should_match_complete_biasless_cross_entropy_reverse_when_reversing_the_biasless_cross_entropy_cache() raises:
    # Given: A two-block classifier retaining probability and exact classes.
    var model = _model(output_bias=False, block_count=2, output_width=3)
    var source = _initialize(model, UInt64(0x123))
    var gpu = _gpu_engine[DType.float32](
        source, _workload(2, "softmax_cross_entropy")
    )
    _ = gpu.execute_forward(
        _input_values(),
        "gpu-ce-backward",
        ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
        ForwardOutputCapture.capture(),
    )
    # When: The resident reverse consumes the selected-loss cache.
    var result = gpu.execute_backward("gpu-ce-backward")
    var replica_source = _initialize(model, UInt64(0x123))
    var replica_engine = _gpu_engine[DType.float32](
        replica_source, _workload(2, "softmax_cross_entropy")
    )
    _ = replica_engine.execute_forward(
        _input_values(),
        "gpu-ce-backward",
        ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_backward("gpu-ce-backward")
    # Then: Stores repeat bitwise; independent numerical accuracy is NoEvidence.
    _assert_matches_replica(result, replica)
    _assert_fp32_result(gpu, result, gpu.parameter_generation_id())
    assert_equal(result.loss_identity, "softmax_cross_entropy")
    assert_equal(result.gradient_count(), UInt64(11))
    assert_equal(gpu.has_forward_cache(), False)


def test_should_consume_biasless_and_biased_bfloat16_cross_entropy_once_when_reversing_both_bfloat16_output_heads() raises:
    # Given: Both classifier heads with retained fp32 probability and uint32 labels.
    for output_bias in [False, True]:
        var model = _model(
            output_bias=output_bias, block_count=2, output_width=3
        )
        var source = _bfloat16_scale_source(model)
        var gpu = _gpu_engine[DType.bfloat16](
            source, _workload(2, "softmax_cross_entropy")
        )
        _ = gpu.execute_forward(
            _input_values(),
            "gpu-bf16-ce-backward",
            ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
            ForwardOutputCapture.capture(),
        )
        var mismatch_refused = False
        try:
            _ = gpu.execute_backward("wrong-batch")
        except _:
            mismatch_refused = True
        assert_equal(mismatch_refused, True)
        assert_equal(gpu.has_forward_cache(), True)
        # When: Matching reverse consumes the complete cache and a replica repeats.
        var result = gpu.execute_backward("gpu-bf16-ce-backward")
        var replica_source = _bfloat16_scale_source(model)
        var replica_engine = _gpu_engine[DType.bfloat16](
            replica_source, _workload(2, "softmax_cross_entropy")
        )
        _ = replica_engine.execute_forward(
            _input_values(),
            "gpu-bf16-ce-backward",
            ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
            ForwardOutputCapture.capture(),
        )
        var replica = replica_engine.execute_backward("gpu-bf16-ce-backward")
        # Then: Stores repeat, bias inventory matches, and authority is one-shot.
        _assert_matches_replica(result, replica)
        assert_equal(result.loss_identity, "softmax_cross_entropy")
        assert_equal(result.batch_identity, "gpu-bf16-ce-backward")
        assert_equal(
            result.gradient_count(),
            UInt64(12) if output_bias else UInt64(11),
        )
        assert_equal(result.compute_dtype, "bf16")
        assert_equal(gpu.has_forward_cache(), False)
        var replay_refused = False
        try:
            _ = gpu.execute_backward("gpu-bf16-ce-backward")
        except _:
            replay_refused = True
        assert_equal(replay_refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
