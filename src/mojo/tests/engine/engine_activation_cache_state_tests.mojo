"""ModelEngine activation-cache export, validation, and restore round-trip tests."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.engine import EngineStateArtifact, InitializedEngine
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.engine.portable.portable_cache_validation import (
    validate_activation_cache_parameters,
    validate_activation_cache_payload,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    portable_tensor_payloads,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    read_tensor_pack,
    write_tensor_pack,
)
from tests.dtype_conversion.dtype_conversion_support import _execution
from tests.graph.graph_backward_support import (
    _cpu_backward,
    _cpu_backward_refusal,
    _gradient_bits,
    _scalar_engine,
)
from tests.graph.graph_forward_support import _cpu_engine, _workload


def _records(bytes: List[UInt8]) raises -> List[TensorRecord]:
    try:
        var digest = hash_tensor_pack(bytes)
        var pack = read_tensor_pack(
            bytes,
            digest,
            ResourceBudget(UInt64(len(bytes)), UInt32.MAX, UInt64(len(bytes))),
        )
        return pack.records()
    except error:
        raise Error(
            "unexpected_native_cache_decode_refusal:" + error.identifier()
        )


def _artifact_for(
    source: InitializedEngine, bytes: List[UInt8]
) raises -> EngineStateArtifact:
    var digest: String
    try:
        digest = hash_tensor_pack(bytes)
    except error:
        raise Error("unexpected_cache_hash_refusal:" + error.identifier())
    try:
        return EngineStateArtifact(
            UInt64(len(bytes)),
            digest,
            source.parameter_generation_id(),
            source.parameter_fingerprint_sha256(),
        )
    except error:
        raise Error("unexpected_cache_artifact_refusal:" + error.identifier())


def _validate_records(
    source: InitializedEngine,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
    dtype: String,
) raises -> List[TensorRecord]:
    var workload = _workload()
    var execution = _execution(dtype)
    var records: List[TensorRecord]
    try:
        records = validate_activation_cache_payload(
            source.model_configuration(),
            workload,
            execution,
            bytes,
            artifact,
        )
        validate_activation_cache_parameters(source, execution, records)
    except error:
        raise Error("unexpected_cache_validation_refusal:" + error.identifier())
    return records^


def _validation_refusal(
    source: InitializedEngine,
    bytes: List[UInt8],
    artifact: EngineStateArtifact,
    dtype: String,
) raises -> String:
    var workload = _workload()
    var execution = _execution(dtype)
    try:
        var records = validate_activation_cache_payload(
            source.model_configuration(),
            workload,
            execution,
            bytes,
            artifact,
        )
        validate_activation_cache_parameters(source, execution, records)
    except error:
        return error.identifier()
    return "not_refused"


def test_should_preserve_backward_authority_when_native_fp32_cache_is_dumped() raises:
    # Given: One scalar graph runtime with one completed forward pass.
    var source = _scalar_engine()
    var workload = _workload()
    var execution = _execution("fp32")
    var runtime = _cpu_engine[DType.float32](source, workload)
    _ = runtime.execute_forward(
        [Float32(2.0)], "native-cache", ModelLossInput.mse([Float32(1.5)])
    )
    # When: The activation cache is exported twice without running another forward.
    var first = runtime.export_activation_cache(execution)
    var second = runtime.export_activation_cache(execution)
    var records = _records(first)
    # Then: Bytes repeat, inventory is complete, and the live cache runs backward once.
    assert_equal(first, second)
    assert_equal(len(records), Int(source.parameter_count()) + 13)
    for index in range(len(records)):
        assert_equal(records[index].element_data_type().identifier(), "fp32")
    assert_equal(runtime.has_forward_cache(), True)
    var backward = _cpu_backward(runtime, "native-cache")
    assert_equal(backward.gradient_count(), source.parameter_count())
    assert_equal(runtime.has_forward_cache(), False)


def test_should_keep_fp32_statistics_when_bf16_native_cache_is_dumped() raises:
    # Given: One BF16 runtime after a forward pass.
    var source = _scalar_engine()
    var runtime = _cpu_engine[DType.bfloat16](source, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)],
        "native-bf16-cache",
        ModelLossInput.mse([Float32(1.5)]),
    )
    # When: Cache export projects raw stored tensors without reconversion.
    var records = _records(runtime.export_activation_cache(_execution("bf16")))
    var statistic_count = 0
    # Then: Four normalization statistics remain FP32; all other tensors remain BF16.
    for index in range(len(records)):
        var name = records[index].name()
        var statistic = name.endswith(".mean_square") or name.endswith(
            ".inverse_root_mean_square"
        )
        assert_equal(
            records[index].element_data_type().identifier(),
            "fp32" if statistic else "bf16",
        )
        if statistic:
            statistic_count += 1
    assert_equal(statistic_count, 4)


def test_should_reject_export_when_runtime_has_no_forward_cache() raises:
    # Given: One freshly initialized runtime without any completed forward pass.
    var source = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](source, _workload())
    var execution = _execution("fp32")
    var refusal = String("not_refused")
    # When: Cache export is called before forward executes.
    try:
        _ = runtime.export_activation_cache(execution)
    except error:
        refusal = error.message()
    # Then: Export fails closed with stale_or_missing_cache.
    assert_equal(refusal, "model_engine:stale_or_missing_cache")


def _roundtrip[dtype: DType](dtype_name: String) raises:
    var source = _scalar_engine()
    var workload = _workload()
    var execution = _execution(dtype_name)
    var original = _cpu_engine[dtype](source, workload)
    _ = original.execute_forward(
        [Float32(2.0)],
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    var bytes_before = original.export_activation_cache(execution)
    var artifact = _artifact_for(source, bytes_before)
    var validated = _validate_records(
        source, bytes_before, artifact, dtype_name
    )
    var restored = _cpu_engine[dtype](source, workload)
    restored.restore_activation_cache(
        portable_tensor_payloads(validated),
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    assert_equal(restored.export_activation_cache(execution), bytes_before)
    var expected = _cpu_backward(original, "native-cache-roundtrip")
    var actual = _cpu_backward(restored, "native-cache-roundtrip")
    assert_equal(actual.loss_bits, expected.loss_bits)
    assert_equal(actual.input_gradient_bits, expected.input_gradient_bits)
    assert_equal(actual.gradient_count(), expected.gradient_count())
    for index in range(Int(actual.gradient_count())):
        assert_equal(
            _gradient_bits(actual, UInt64(index)),
            _gradient_bits(expected, UInt64(index)),
        )
    assert_equal(
        _cpu_backward_refusal(restored, "native-cache-roundtrip")[1],
        "model_engine:stale_or_missing_cache",
    )
    var replay = _cpu_engine[dtype](source, workload)
    replay.restore_activation_cache(
        portable_tensor_payloads(validated),
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    var repeated = _cpu_backward(replay, "native-cache-roundtrip")
    assert_equal(repeated.loss_bits, expected.loss_bits)


def test_should_restore_exact_backward_when_immutable_native_cache_is_fp32() raises:
    # Given: One complete FP32 activation cache and fresh ModelEngine owners.
    # When: Validated tensors restore cache authority without running forward.
    # Then: Backward agrees bit-for-bit, authority is one-use, and bytes replay.
    _roundtrip[DType.float32]("fp32")


def test_should_restore_exact_backward_when_immutable_native_cache_is_bf16() raises:
    # Given: BF16 compute tensors and separately stored FP32 statistics.
    # When: Validated tensors restore cache authority on a fresh BF16 ModelEngine.
    # Then: Backward stores and gradients agree without reconversion.
    _roundtrip[DType.bfloat16]("bf16")


def test_should_leave_native_owner_unchanged_when_cache_authentication_fails() raises:
    # Given: Actual cache bytes and metadata, plus a bit-flipped copy.
    var source = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](source, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)],
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    var bytes = runtime.export_activation_cache(_execution("fp32"))
    var artifact = _artifact_for(source, bytes)
    var corrupted = bytes.copy()
    corrupted[0] ^= UInt8(1)
    # When: Digest authentication checks the corrupted bytes.
    var refusal = _validation_refusal(source, corrupted, artifact, "fp32")
    # Then: Authentication fails closed before restore, and valid bytes still restore.
    assert_equal(refusal, "complete_file_sha256_mismatch")
    var valid = _validate_records(source, bytes, artifact, "fp32")
    var target = _cpu_engine[DType.float32](source, _workload())
    target.restore_activation_cache(
        portable_tensor_payloads(valid),
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    assert_equal(target.has_forward_cache(), True)


def test_should_reject_self_consistent_cache_when_stored_compute_parameters_do_not_match() raises:
    # Given: Canonical cache bytes with one mutated compute-parameter word and matching digest.
    var source = _scalar_engine()
    var runtime = _cpu_engine[DType.float32](source, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)],
        "native-cache-roundtrip",
        ModelLossInput.mse([Float32(1.5)]),
    )
    var records = _records(runtime.export_activation_cache(_execution("fp32")))
    var bytes: List[UInt8]
    try:
        for index in range(len(records)):
            if records[index].name() == "parameters.input_projection.weight":
                var payload = records[index].payload()
                payload[0] ^= UInt8(1)
                records[index] = TensorRecord(
                    records[index].name(),
                    records[index].element_data_type(),
                    records[index].shape(),
                    payload,
                )
        bytes = write_tensor_pack(
            records, ResourceBudget(UInt64.MAX, UInt32.MAX, UInt64.MAX)
        )
    except error:
        raise Error(
            "unexpected_cache_mutation_encoding_refusal:" + error.identifier()
        )
    var changed = _artifact_for(source, bytes)
    # When: Payload authentication succeeds and cached parameters join master weights.
    var refusal = _validation_refusal(source, bytes, changed, "fp32")
    # Then: A self-consistent cache with altered parameters fails closed.
    assert_equal(refusal, "parameter_fingerprint_mismatch")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
