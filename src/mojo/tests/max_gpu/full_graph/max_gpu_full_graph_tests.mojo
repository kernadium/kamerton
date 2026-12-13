"""Physical BDD tests for resident GRAPH-001 execution slices."""

from std.memory import bitcast
from std.testing import TestSuite, assert_equal

from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ModelForwardGeometry,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    GpuBufferSlot,
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelLossInput,
)
from tests.graph.graph_forward_support import _initialize, _model, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import (
    _assert_bfloat16_scale_round_in,
    _assert_physical_result,
    _bfloat16_bits,
    _bfloat16_scale_source,
    _boundary_projection_bits,
    _boundary_residual_bits,
    _gpu_engine,
    _input_values,
    _mse_target_values,
    _reordered_source,
)
from tests.tensor_view_support import _assert_bits


def _upload_bf16_bits(
    mut engine: ModelEngine[MaxGpuComputeBackend[DType.bfloat16]],
    bits: List[UInt16],
) raises -> GpuBufferSlot[DType.bfloat16]:
    var bytes = List[UInt8](capacity=len(bits) * 2)
    for word in bits:
        bytes.append(UInt8(word & UInt16(0xFF)))
        bytes.append(UInt8((word >> UInt16(8)) & UInt16(0xFF)))
    return engine._backend.upload_compute_bytes(bytes, len(bits))


@fieldwise_init
struct _BoundaryObservation(Movable):
    var next_residual: List[UInt64]
    var normalized: List[UInt64]
    var mean_square: List[UInt64]
    var inverse_rms: List[UInt64]
    var status: Int32


def _run_bf16_boundary(
    mut engine: ModelEngine[MaxGpuComputeBackend[DType.bfloat16]],
    residual_bits: List[UInt16],
    projection_bits: List[UInt16],
) raises -> _BoundaryObservation:
    var residual = _upload_bf16_bits(engine, residual_bits)
    var projection = _upload_bf16_bits(engine, projection_bits)
    var next_residual = engine._backend.alloc_compute(4)
    var normalized = engine._backend.alloc_compute(4)
    var mean_square = engine._backend.alloc_f32(2)
    var inverse_rms = engine._backend.alloc_f32(2)
    var status = engine._backend.alloc_i32(1)
    engine._backend.reset_status(status)
    engine._backend.residual_forward(
        residual, projection, next_residual, 4, status
    )
    var geometry = ModelForwardGeometry.from_model(
        engine.model_configuration(), 2
    )
    engine._backend.rms_norm_forward(
        next_residual,
        engine._compute_parameters.blocks[1].normalization_scale,
        normalized,
        mean_square,
        inverse_rms,
        BatchWidth(2, 2),
        geometry.rms_epsilon,
        status,
    )
    var code = engine._backend.read_status(status)
    if code != 0:
        return _BoundaryObservation(
            List[UInt64](),
            List[UInt64](),
            List[UInt64](),
            List[UInt64](),
            code,
        )
    return _BoundaryObservation(
        engine._backend.download_compute_bits(next_residual),
        engine._backend.download_compute_bits(normalized),
        engine._backend.download_f32_bits(mean_square),
        engine._backend.download_f32_bits(inverse_rms),
        code,
    )


def test_should_execute_bfloat16_inter_block_boundary_from_fp32_master_when_normalizing_the_next_block_with_rounded_master_gains() raises:
    # Given: A two-block engine whose second gain distinguishes bf16 round-in.
    var source = _bfloat16_scale_source(_model(block_count=2, output_width=3))
    _assert_bfloat16_scale_round_in(source)
    var gpu = _gpu_engine[DType.bfloat16](source, _workload(2))
    # When: Residual storage feeds the next block's RMSNorm twice on device.
    var first = _run_bf16_boundary(
        gpu, _boundary_residual_bits(), _boundary_projection_bits()
    )
    var repeated = _run_bf16_boundary(
        gpu, _boundary_residual_bits(), _boundary_projection_bits()
    )
    # Then: Every declared store repeats on this route; accuracy is NoEvidence.
    assert_equal(first.status, Int32(0))
    assert_equal(repeated.status, Int32(0))
    _assert_bits(first.next_residual, repeated.next_residual)
    _assert_bits(first.normalized, repeated.normalized)
    _assert_bits(first.mean_square, repeated.mean_square)
    _assert_bits(first.inverse_rms, repeated.inverse_rms)
    assert_equal(len(first.next_residual), 4)
    assert_equal(len(first.normalized), 4)
    assert_equal(len(first.mean_square), 2)
    assert_equal(len(first.inverse_rms), 2)
    assert_equal(gpu.has_forward_cache(), False)


def test_should_preserve_cache_and_retry_after_bfloat16_boundary_refusal_when_a_private_boundary_candidate_overflows() raises:
    # Given: A fresh two-block engine and finite bf16 operands overflowing add.
    var source = _bfloat16_scale_source(_model(block_count=2, output_width=3))
    var gpu = _gpu_engine[DType.bfloat16](source, _workload(2))
    var maximum = UInt64(0x7F7F)
    var overflow = _bfloat16_bits([maximum, maximum, maximum, maximum])
    # When: Postflight observes the private nonfinite residual candidate.
    var refused = _run_bf16_boundary(gpu, overflow, overflow)
    # Then: No partial cache exists, retry works, and later cache authority wins.
    assert_equal(refused.status, STATUS_NON_FINITE)
    assert_equal(gpu.has_forward_cache(), False)
    var retry = _run_bf16_boundary(
        gpu, _boundary_residual_bits(), _boundary_projection_bits()
    )
    assert_equal(retry.status, Int32(0))
    assert_equal(gpu.has_forward_cache(), False)
    _ = gpu.execute_forward(
        _input_values(),
        "gpu-bf16-boundary-cache",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    assert_equal(gpu.has_forward_cache(), True)
    assert_equal(
        gpu._forward_cache.value().batch_identity, "gpu-bf16-boundary-cache"
    )


def test_should_execute_complete_two_block_mse_graph_with_bias_resident_when_running_the_full_biased_fp32_graph() raises:
    # Given: A two-block fp32 MSE configuration with its output bias enabled.
    var source = _initialize(
        _model(block_count=2, output_width=3), UInt64(0x123)
    )
    var gpu = _gpu_engine[DType.float32](source, _workload(2))
    var replica_engine = _gpu_engine[DType.float32](source, _workload(2))
    # When: Projection, both blocks, final norm, biased head, and loss execute.
    var result = gpu.execute_forward(
        _input_values(),
        "gpu-mse-physical",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_forward(
        _input_values(),
        "gpu-mse-physical",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    # Then: Outputs repeat bitwise and replay refuses while cache is live.
    _assert_physical_result(gpu, result, replica)
    assert_equal(result.loss_identity, "mean_squared_error")
    assert_equal(result.storage_dtype, "fp32")
    assert_equal(gpu.has_forward_cache(), True)
    assert_equal(len(gpu._forward_cache.value().blocks), 2)
    assert_equal(gpu._forward_cache.value().batch_identity, "gpu-mse-physical")
    var replay_refused = False
    try:
        _ = gpu.execute_forward(
            _input_values(),
            "gpu-mse-replay",
            ModelLossInput.mse(_mse_target_values()),
            ForwardOutputCapture.capture(),
        )
    except _:
        replay_refused = True
    assert_equal(replay_refused, True)
    assert_equal(gpu._forward_cache.value().batch_identity, "gpu-mse-physical")


def test_should_execute_complete_two_block_mse_graph_in_bfloat16_storage_when_running_the_full_biased_bfloat16_graph() raises:
    # Given: A biased two-block graph with one discriminating fp32 master gain.
    var source = _bfloat16_scale_source(_model(block_count=2, output_width=3))
    var gpu = _gpu_engine[DType.bfloat16](source, _workload(2))
    var replica_engine = _gpu_engine[DType.bfloat16](source, _workload(2))
    # When: The ordinary physical entry executes every declared bf16 store.
    var result = gpu.execute_forward(
        _input_values(),
        "gpu-bf16-mse-physical",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_forward(
        _input_values(),
        "gpu-bf16-mse-physical",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    # Then: Final stores repeat on this route; independent accuracy is NoEvidence.
    _assert_physical_result(gpu, result, replica)
    assert_equal(result.loss_identity, "mean_squared_error")
    assert_equal(result.storage_dtype, "bf16")
    assert_equal(gpu.has_forward_cache(), True)
    assert_equal(len(gpu._forward_cache.value().blocks), 2)
    assert_equal(
        gpu._forward_cache.value().batch_identity, "gpu-bf16-mse-physical"
    )


def test_should_publish_no_bfloat16_cache_until_full_graph_postflight_when_bfloat16_round_in_overflows() raises:
    # Given: A fresh graph whose finite fp32 input overflows during bf16 round-in.
    var source = _initialize(
        _model(block_count=2, output_width=3), UInt64(0x123)
    )
    var gpu = _gpu_engine[DType.bfloat16](source, _workload(2))
    var invalid = _input_values()
    invalid[0] = bitcast[DType.float32](UInt32(0x7F7FFFFF))
    var observed = Int32(0)
    # When: The private candidate reaches its sole status postflight.
    try:
        _ = gpu.execute_forward(
            invalid,
            "gpu-bf16-overflow",
            ModelLossInput.mse(_mse_target_values()),
            ForwardOutputCapture.capture(),
        )
    except error:
        observed = error.exit_code()
    # Then: Failure is atomic, a valid retry publishes, and replay preserves it.
    assert_equal(observed, Int32(3))
    assert_equal(gpu.has_forward_cache(), False)
    _ = gpu.execute_forward(
        _input_values(),
        "gpu-bf16-retry",
        ModelLossInput.mse(_mse_target_values()),
        ForwardOutputCapture.capture(),
    )
    assert_equal(gpu._forward_cache.value().batch_identity, "gpu-bf16-retry")
    var replay_error = String("not_refused")
    try:
        _ = gpu.execute_forward(
            _input_values(),
            "gpu-bf16-replay",
            ModelLossInput.mse(_mse_target_values()),
            ForwardOutputCapture.capture(),
        )
    except error:
        replay_error = error.message()
    assert_equal(replay_error, "model_engine:stale_or_missing_cache")
    assert_equal(gpu._forward_cache.value().batch_identity, "gpu-bf16-retry")


def test_should_execute_complete_two_block_cross_entropy_graph_resident_when_running_the_full_cross_entropy_graph() raises:
    # Given: A two-block fp32 cross-entropy configuration without output bias.
    var source = _initialize(
        _model(output_bias=False, block_count=2, output_width=3), UInt64(0x123)
    )
    var gpu = _gpu_engine[DType.float32](
        source, _workload(2, "softmax_cross_entropy")
    )
    var replica_engine = _gpu_engine[DType.float32](
        source, _workload(2, "softmax_cross_entropy")
    )
    # When: The full graph and stable selected loss execute without host handoff.
    var result = gpu.execute_forward(
        _input_values(),
        "gpu-ce-physical",
        ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
        ForwardOutputCapture.capture(),
    )
    var replica = replica_engine.execute_forward(
        _input_values(),
        "gpu-ce-physical",
        ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
        ForwardOutputCapture.capture(),
    )
    # Then: Stores repeat on this route and probabilities remain device-owned.
    _assert_physical_result(gpu, result, replica)
    assert_equal(result.loss_identity, "softmax_cross_entropy")
    assert_equal(len(gpu._forward_cache.value().blocks), 2)
    assert_equal(
        Bool(gpu._forward_cache.value().loss_cache.softmax_probability), True
    )


def test_should_execute_biasless_and_biased_cross_entropy_in_bfloat16_storage_when_running_both_bfloat16_output_heads() raises:
    # Given: Both lawful two-block bf16 classifier head configurations.
    for output_bias in [False, True]:
        var source = _bfloat16_scale_source(
            _model(output_bias=output_bias, block_count=2, output_width=3)
        )
        var gpu = _gpu_engine[DType.bfloat16](
            source, _workload(2, "softmax_cross_entropy")
        )
        var replica_engine = _gpu_engine[DType.bfloat16](
            source, _workload(2, "softmax_cross_entropy")
        )
        # When: The ordinary resident graph retains fp32 probability + classes.
        var result = gpu.execute_forward(
            _input_values(),
            "gpu-bf16-ce-forward",
            ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
            ForwardOutputCapture.capture(),
        )
        var replica = replica_engine.execute_forward(
            _input_values(),
            "gpu-bf16-ce-forward",
            ModelLossInput.cross_entropy([UInt32(0), UInt32(2)]),
            ForwardOutputCapture.capture(),
        )
        # Then: Head stores and fp32 loss repeat; accuracy remains NoEvidence.
        _assert_physical_result(gpu, result, replica)
        assert_equal(result.loss_identity, "softmax_cross_entropy")
        assert_equal(result.storage_dtype, "bf16")
        assert_equal(gpu.has_forward_cache(), True)
        assert_equal(len(gpu._forward_cache.value().blocks), 2)
        assert_equal(
            gpu._forward_cache.value().batch_identity, "gpu-bf16-ce-forward"
        )
        assert_equal(
            Bool(gpu._forward_cache.value().loss_cache.softmax_probability),
            True,
        )


def test_should_publish_no_cache_when_runtime_input_is_nonfinite() raises:
    # Given: A fresh physical engine and one nonfinite input lane.
    var source = _initialize(_model(), UInt64(0x123))
    var gpu = _gpu_engine[DType.float32](source, _workload())
    var invalid = bitcast[DType.float32](UInt32(0x7FC00001))
    var refused = False
    # When: Preflight sees the invalid lane before any runtime allocation.
    try:
        _ = gpu.execute_forward(
            [invalid, Float32(0)],
            "gpu-invalid-input",
            ModelLossInput.mse([Float32(0), Float32(0)]),
            ForwardOutputCapture.capture(),
        )
    except error:
        refused = error.exit_code() == Int32(3)
    # Then: No partial activation authority is published.
    assert_equal(refused, True)
    assert_equal(gpu.has_forward_cache(), False)


def test_should_refuse_reordered_parameter_inventory_before_publication_when_inventory_entries_swap_canonical_positions() raises:
    # Given: Valid parameter descriptors and values in a noncanonical order.
    var source = _reordered_source(_model())
    var refused = False
    # When: The persistent GPU owner authenticates the full inventory.
    try:
        _ = _gpu_engine[DType.float32](source, _workload())
    except _:
        refused = True
    # Then: Equal count and individually valid tensors cannot authorize upload.
    assert_equal(refused, True)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
