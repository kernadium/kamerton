"""Real cached ordinary forward composition; supplied schema facts do not claim build admission."""

from std.collections import List
from std.memory import bitcast
from std.testing import assert_equal, TestSuite

from kamerton_mojo.configuration import (
    LossIdentity,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.model_engine import ModelEngine, ModelLossInput
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    portable_tensor_payloads,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    read_tensor_pack,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward,
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_backward_support import (
    _cpu_backward,
    _gradient_bits,
    _gradient_name,
    _scalar_engine,
)
from tests.graph.graph_forward_support import (
    _cpu_engine,
    _initialize,
    _model,
    _workload,
)
from tests.tensor_view_support import _data_type
from tests.ordinary.ordinary_forward_tests import (
    _configuration,
    _inputs,
    _request,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_graph_snapshot_tests import _canonical, _field
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _cache_request(loss: Bool, dtype: String) raises -> EngineRequest:
    var inputs = _inputs(loss)
    var request = _request(loss, dtype, inputs)
    request._expected_outputs.append(
        OutputDeclaration(
            "activation_cache",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "activation_cache.stpk",
        )
    )
    var bytes: List[UInt8]
    try:
        bytes = _canonical_request_bytes(request)
    except _:
        raise Error("invalid_cached_forward_request_fixture")
    return _parse(String(from_utf8=bytes))


def _expected_cache_bytes[
    dtype: DType
](
    workload: WorkloadConfiguration,
    batch_identity: String,
    loss: Bool,
    dtype_name: String,
) raises -> List[UInt8]:
    var engine = _scalar_engine()
    var runtime = _cpu_engine[dtype](engine, workload)
    var loss_input = ModelLossInput.mse(
        [Float32(0.0)]
    ) if loss else ModelLossInput.none()
    _ = runtime.execute_forward([Float32(2.0)], batch_identity, loss_input)
    return runtime.export_activation_cache(_execution(dtype_name))


def _assert_cached_forward(loss: Bool, dtype: String) raises:
    # Given: Explicit current source artifacts and cache output, with schema-only producer fact fixtures.
    var inputs = _inputs(loss)
    var request = _cache_request(loss, dtype)
    var configuration = _configuration(loss, dtype)
    var expected_bytes: List[UInt8]
    var workload: WorkloadConfiguration
    try:
        workload = configuration.workload_configuration()
    except _:
        raise Error("invalid_cached_forward_workload_fixture")
    if dtype == "fp32":
        expected_bytes = _expected_cache_bytes[DType.float32](
            workload, request.request_id(), loss, dtype
        )
    else:
        expected_bytes = _expected_cache_bytes[DType.bfloat16](
            workload, request.request_id(), loss, dtype
        )
    var value = _value(_fixture())
    var cache_bytes: List[UInt8]
    var report_bytes: List[UInt8]
    var prepared: PreparedGraphArtifacts
    var request_sha = _hash(request._source_snapshot())
    try:
        var producer = admit_mojo_snapshot_producer(value)
        prepared = prepare_forward_artifacts(
            request,
            inputs,
            Optional(producer^),
            Optional(
                SnapshotConsumedVersions(
                    '{"graph":"unit_graph_v1"}',
                    '{"tensorpack":"kamerton:tensorpack:1.0"}',
                    '{"engine":"kamerton:engine_protocol:1.0"}',
                )
            ),
        )
    except _:
        raise Error("unexpected_cached_forward_preparation_refusal")
    var outputs = prepared.outputs()
    cache_bytes = outputs[len(outputs) - 1].bytes()
    try:
        report_bytes = encode_success_report(
            request, request_sha, outputs, prepared.provenance()
        )
    except _:
        raise Error("unexpected_cached_forward_report_encoding_refusal")
    # When: The real native graph runs once and publishes only private prepared artifact bytes.
    var provenance: RunnerJsonValue
    try:
        var report = _parse_canonical_report(report_bytes)
        provenance = report.provenance.copy()
    except _:
        raise Error("unexpected_cached_forward_report_refusal")
    # Then: Retained cache bytes match native authority and current snapshot facts are not omitted.
    assert_equal(cache_bytes, expected_bytes)
    var snapshots = _field(provenance, "snapshots")
    var tokens = snapshots.tokens()
    assert_equal(tokens[0].kind().identifier(), "array_start")
    assert_equal(tokens[1].kind().identifier(), "object_start")
    assert_equal(_canonical(_field(provenance, "update_evidence")), "null")


def test_should_prepare_output_loss_cache_and_inline_provenance_when_cached_route_is_fp32() raises:
    # Given: Authenticated fp32 source artifacts and an explicit target.
    # When: Native cached-forward preparation retains its real private cache and provenance.
    _assert_cached_forward(True, "fp32")
    # Then: Output, loss and cache match exact native bytes and inline snapshot identities.


def test_should_prepare_output_and_cache_without_loss_when_cached_bf16_route_has_no_target() raises:
    # Given: Authenticated bf16 source artifacts without a target input.
    # When: Native cached-forward preparation retains its real private cache and provenance.
    _assert_cached_forward(False, "bf16")
    # Then: Output and cache match exact native bytes without target or loss claims.


def test_should_fail_explicitly_when_cached_forward_has_no_real_producer_context() raises:
    # Given: A valid authenticated cached request without build-consumed decision and producer facts.
    var inputs = _inputs(True)
    var request = _cache_request(True, "fp32")
    var code = Int32(-1)
    var unimplemented = False
    # When: The cache-free source facade cannot fulfill its declared cached output.
    try:
        _ = prepare_forward(request, inputs)
    except error:
        code = error.exit_code()
        unimplemented = error.is_unimplemented()
    # Then: Failed/unimplemented exit one is explicit, with no cache omission or empty success report.
    assert_equal(code, Int32(1))
    assert_equal(unimplemented, True)


def _decode_cache_payloads(
    cache_bytes: List[UInt8],
) raises -> List[PortableTensorPayload]:
    var records: List[TensorRecord]
    try:
        var digest = hash_tensor_pack(cache_bytes)
        var pack = read_tensor_pack(
            cache_bytes,
            digest,
            ResourceBudget(
                UInt64(len(cache_bytes)), UInt32.MAX, UInt64(len(cache_bytes))
            ),
        )
        records = pack.records()
    except _:
        raise Error("unexpected_cache_payload_decode_refusal")
    return portable_tensor_payloads(records)


def _assert_model_engine_roundtrip[
    dtype: DType
](
    dtype_name: String,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    input_values: List[Float32],
    loss_input: ModelLossInput,
) raises:
    var source = _initialize(model, 0x456)
    var execution = _execution(dtype_name)
    var live_engine = _cpu_engine[dtype](source, workload)
    var actual_cache: List[UInt8]
    try:
        _ = live_engine.execute_forward(input_values, "batch-1", loss_input)
        actual_cache = live_engine.export_activation_cache(execution)
    except error:
        raise Error(
            "unexpected_model_engine_forward_refusal:" + error.message()
        )
    var expected_bwd = _cpu_backward(live_engine, "batch-1")
    var payloads = _decode_cache_payloads(actual_cache)
    var restored = _cpu_engine[dtype](source, workload)
    restored.restore_activation_cache(payloads, "batch-1", loss_input)
    assert_equal(restored.export_activation_cache(execution), actual_cache)
    var actual_bwd = _cpu_backward(restored, "batch-1")
    assert_equal(actual_bwd.loss_bits, expected_bwd.loss_bits)
    assert_equal(
        actual_bwd.input_gradient_bits, expected_bwd.input_gradient_bits
    )
    assert_equal(actual_bwd.gradient_count(), expected_bwd.gradient_count())
    for index in range(Int(actual_bwd.gradient_count())):
        assert_equal(
            _gradient_name(actual_bwd, UInt64(index)),
            _gradient_name(expected_bwd, UInt64(index)),
        )
        assert_equal(
            _gradient_bits(actual_bwd, UInt64(index)),
            _gradient_bits(expected_bwd, UInt64(index)),
        )


def test_should_match_graph_forward_cache_and_backward_when_model_engine_uses_mse() raises:
    # Given: Multi-block models with and without output bias in fp32 and bf16.
    var input_values: List[Float32] = [
        Float32(0.5),
        Float32(-1.25),
        Float32(1.75),
        Float32(0.25),
        Float32(-0.5),
        Float32(1.0),
    ]
    var target_values: List[Float32] = [
        Float32(0.25),
        Float32(-0.75),
        Float32(1.5),
        Float32(-0.125),
    ]
    var workload = _workload(batch_size=2, loss_identifier="mean_squared_error")
    var loss_input = ModelLossInput.mse(target_values^)
    # When: ModelEngine executes forward, exports cache, restores on a fresh engine, and runs backward.
    for output_bias in [True, False]:
        var model = _model(
            output_bias=output_bias,
            output_width=2,
            block_count=2,
            input_width=3,
            model_width=4,
            intermediate_width=5,
        )
        _assert_model_engine_roundtrip[DType.float32](
            "fp32", model, workload, input_values, loss_input
        )
        _assert_model_engine_roundtrip[DType.bfloat16](
            "bf16", model, workload, input_values, loss_input
        )
    # Then: Output, cache bytes, and every backward gradient match live reverse bit-for-bit.


def test_should_match_graph_forward_cache_and_backward_when_model_engine_uses_cross_entropy() raises:
    # Given: A two-block four-class model and cross-entropy targets in fp32 and bf16.
    var model = _model(
        output_bias=True,
        output_width=4,
        block_count=2,
        input_width=3,
        model_width=4,
        intermediate_width=5,
    )
    var workload = _workload(
        batch_size=2, loss_identifier="softmax_cross_entropy"
    )
    var input_values: List[Float32] = [
        Float32(0.5),
        Float32(-1.25),
        Float32(1.75),
        Float32(0.25),
        Float32(-0.5),
        Float32(1.0),
    ]
    var loss_input = ModelLossInput.cross_entropy([UInt32(1), UInt32(3)])
    # When: ModelEngine executes forward, exports cache, restores on a fresh engine, and runs backward.
    _assert_model_engine_roundtrip[DType.float32](
        "fp32", model, workload, input_values, loss_input
    )
    _assert_model_engine_roundtrip[DType.bfloat16](
        "bf16", model, workload, input_values, loss_input
    )
    # Then: Output, cache bytes, and every backward gradient match live reverse bit-for-bit.


def test_should_refuse_with_usage_or_numerical_exit_when_model_engine_inputs_are_invalid() raises:
    # Given: A two-class cross-entropy ModelEngine over CpuComputeBackend.
    var model = _model(
        output_width=2, input_width=2, model_width=2, intermediate_width=2
    )
    var workload = _workload(
        batch_size=1, loss_identifier="softmax_cross_entropy"
    )
    var source = _initialize(model)
    var backend = CpuComputeBackend[DType.float32](model, workload)
    var engine: ModelEngine[CpuComputeBackend[DType.float32]]
    try:
        engine = ModelEngine(backend^, source, workload)
    except error:
        raise Error("unexpected_model_engine_init_refusal:" + error.message())
    var class_exit = Int32(0)
    var ordered_exit = Int32(0)
    var finite_exit = Int32(0)
    var nan_value = bitcast[DType.float32](UInt32(0x7FC00000))
    # When: Invalid class index (with finite or NaN input) and valid-class NaN input run.
    try:
        _ = engine.execute_forward(
            [Float32(1.0), Float32(-0.5)],
            "bad-class",
            ModelLossInput.cross_entropy([UInt32(2)]),
        )
    except error:
        class_exit = error.exit_code()
    try:
        _ = engine.execute_forward(
            [nan_value, Float32(0.0)],
            "bad-class-and-nan",
            ModelLossInput.cross_entropy([UInt32(2)]),
        )
    except error:
        ordered_exit = error.exit_code()
    try:
        _ = engine.execute_forward(
            [nan_value, Float32(0.0)],
            "nan-input",
            ModelLossInput.cross_entropy([UInt32(0)]),
        )
    except error:
        finite_exit = error.exit_code()
    # Then: Usage exit 2 precedes numerical exit 3 and never runs projections.
    assert_equal(class_exit, Int32(2))
    assert_equal(ordered_exit, Int32(2))
    assert_equal(finite_exit, Int32(3))
    assert_equal(engine.has_forward_cache(), False)


def test_should_refuse_cache_restore_when_record_extent_mismatches_model() raises:
    # Given: Exported cache records with the output record truncated to 1 element.
    var model = _model(
        output_width=2, input_width=2, model_width=2, intermediate_width=2
    )
    var workload = _workload(batch_size=1, loss_identifier="mean_squared_error")
    var source = _initialize(model)
    var execution = _execution("fp32")
    var backend = CpuComputeBackend[DType.float32](model, workload)
    var cache_bytes: List[UInt8]
    try:
        var engine = ModelEngine(backend^, source, workload)
        _ = engine.execute_forward(
            [Float32(0.5), Float32(-0.25)],
            "batch-1",
            ModelLossInput.mse([Float32(1.0), Float32(0.0)]),
        )
        cache_bytes = engine.export_activation_cache(execution)
    except error:
        raise Error("unexpected_cache_export_fixture:" + error.message())
    var payloads = _decode_cache_payloads(cache_bytes)
    var tampered = List[PortableTensorPayload](capacity=len(payloads))
    for idx in range(len(payloads)):
        if payloads[idx].name() == "output":
            tampered.append(
                PortableTensorPayload(
                    "output",
                    _data_type("fp32"),
                    [UInt64(1), UInt64(1)],
                    [UInt8(0), UInt8(0), UInt8(0), UInt8(0)],
                )
            )
        else:
            tampered.append(payloads[idx].copy())
    var fresh_backend = CpuComputeBackend[DType.float32](model, workload)
    var refused = String("")
    # When: Direct ModelEngine restore receives the mismatched-extent record.
    try:
        var restored = ModelEngine(fresh_backend^, source, workload)
        restored.restore_activation_cache(
            tampered,
            "batch-1",
            ModelLossInput.mse([Float32(1.0), Float32(0.0)]),
        )
    except error:
        refused = error.message()
    # Then: Restore fails closed with record_extent_mismatch.
    assert_equal(refused, "model_cache:record_extent_mismatch")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
