"""Ordinary backward composes native kernels and exact complete TensorPacks."""

from std.collections import List
from std.testing import assert_equal, TestSuite

from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine.model_backward_result import ModelBackwardResult
from kamerton_mojo.engine.model_forward_port import ModelLossInput
from kamerton_mojo.runner.backward.backward_preparation import (
    prepare_backward,
    prepare_backward_artifacts,
    publish_backward_outputs,
)
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.graph.graph_engine import EncodedBackwardOutputs
from kamerton_mojo.runner.graph.model_graph_execution import (
    encode_model_backward_packs,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.types import (
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    read_tensor_pack,
)
from kamerton_mojo.tensorpack.tensor_view_projection import _record_from_view
from tests.graph.graph_backward_support import (
    _cpu_backward,
    _scalar_engine,
)
from tests.graph.graph_forward_support import _cpu_engine, _workload
from tests.ordinary.ordinary_forward_tests import _inputs, _payload, _request
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.tensor_view_support import _contiguous, _data_type
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_tensor_artifacts_tests import _encode
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


def _backward_request(
    dtype: String, inputs: List[RunnerInputPayload]
) raises -> EngineRequest:
    var request = _request(True, dtype, inputs)
    request._verb = "backward"
    request._expected_outputs = List[OutputDeclaration]()
    for role in ["gradient_snapshot", "backward_output"]:
        request._expected_outputs.append(
            OutputDeclaration(
                role,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                role + ".stpk",
            )
        )
    var bytes: List[UInt8]
    try:
        bytes = _canonical_request_bytes(request)
    except _:
        raise Error("unexpected_backward_request_encoding_refusal")
    return _parse(String(from_utf8=bytes))


def _prepared(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> List[RunnerOutputPayload]:
    try:
        return prepare_backward(request, inputs)
    except error:
        raise Error("unexpected_backward_refusal:" + error.message())


@fieldwise_init
struct _TargetFailureCases(Movable):
    var missing: List[RunnerInputPayload]
    var missing_request: EngineRequest
    var nonfinite: List[RunnerInputPayload]
    var nonfinite_request: EngineRequest


def _target_failure_cases() raises -> _TargetFailureCases:
    var missing = _inputs(False)
    var missing_request = _backward_request("fp32", missing)
    var nonfinite = _inputs(True)
    var target = _contiguous(
        [UInt64(0x7F800000)], [UInt64(1), UInt64(1)], _data_type("fp32")
    )
    nonfinite[2] = _payload("target", _encode("target", target))
    var nonfinite_request = _backward_request("fp32", nonfinite)
    return _TargetFailureCases(
        missing^, missing_request^, nonfinite^, nonfinite_request^
    )


def _records(bytes: List[UInt8]) raises -> List[TensorRecord]:
    var sha = _hash(bytes)
    try:
        return read_tensor_pack(
            bytes,
            sha,
            ResourceBudget(UInt64(len(bytes)), 8, UInt64(len(bytes))),
        ).records()
    except _:
        raise Error("unexpected_backward_output_tensorpack_refusal")


def _record(name: String, view: TensorView) raises -> TensorRecord:
    try:
        return _record_from_view(name, view)
    except _:
        raise Error("unexpected_backward_record_projection_refusal")


def _expected_reverse[dtype: DType]() raises -> ModelBackwardResult:
    var engine = _scalar_engine()
    var runtime = _cpu_engine[dtype](engine, _workload())
    _ = runtime.execute_forward(
        [Float32(2.0)], "reference", ModelLossInput.mse([Float32(0.0)])
    )
    return _cpu_backward(runtime, "reference")


def _assert_native_projection(dtype: String) raises:
    # Given: Independently constructed native authority and exact ordinary source artifacts.
    var inputs = _inputs(True)
    var request = _backward_request(dtype, inputs)
    var expected = (
        _expected_reverse[DType.float32]() if dtype
        == "fp32" else _expected_reverse[DType.bfloat16]()
    )
    # When: Ordinary preparation invokes the real forward and reverse once.
    var outputs = _prepared(request, inputs)
    # Then: Declaration order, every primary FP32 gradient and actual input-gradient stores survive.
    assert_equal(outputs[0].declaration().name(), "gradient_snapshot")
    assert_equal(outputs[1].declaration().name(), "backward_output")
    var gradients = _records(outputs[0].bytes())
    assert_equal(UInt64(len(gradients)), expected.gradient_count())
    for entry_index in range(len(expected.gradients)):
        ref entry = expected.gradients[entry_index]
        var projected = _record(
            entry.canonical_name,
            _contiguous(
                entry.storage_bits.copy(),
                entry.dimensions.copy(),
                _data_type("fp32"),
            ),
        )
        var found = False
        for record_index in range(len(gradients)):
            if gradients[record_index].name() == entry.canonical_name:
                assert_equal(
                    gradients[record_index].element_data_type().identifier(),
                    "fp32",
                )
                assert_equal(gradients[record_index].shape(), projected.shape())
                assert_equal(
                    gradients[record_index].payload(), projected.payload()
                )
                found = True
        assert_equal(found, True)
    var records = _records(outputs[1].bytes())
    assert_equal(len(records), 2)
    var input_record = _record(
        "input_gradient",
        _contiguous(
            expected.input_gradient_bits.copy(),
            [UInt64(1), UInt64(1)],
            _data_type(dtype),
        ),
    )
    var loss_record = _record(
        "loss",
        _contiguous(expected.loss_bits.copy(), [], _data_type("fp32")),
    )
    assert_equal(records[0].name(), "input_gradient")
    assert_equal(records[0].element_data_type().identifier(), dtype)
    assert_equal(records[0].payload(), input_record.payload())
    assert_equal(records[1].name(), "loss")
    assert_equal(records[1].element_data_type().identifier(), "fp32")
    assert_equal(records[1].payload(), loss_record.payload())
    if dtype == "fp32":
        # Independent scalar prediction KAT BF7AC21D squared by the existing MSE kernel.
        assert_equal(expected.loss_bits, [UInt64(0x3F759FB4)])


def test_should_preserve_complete_backward_artifacts_when_route_is_fp32() raises:
    # Given: Complete authenticated ordinary fp32 graph operands and native reverse authority.
    # When: The ordinary native backward preparation projects every declared artifact.
    _assert_native_projection("fp32")
    # Then: Every backward output and primary gradient retains exact fp32 words.


def test_should_preserve_bf16_input_and_fp32_primary_gradients_when_route_is_bf16() raises:
    # Given: Complete authenticated ordinary bf16 graph operands and native reverse authority.
    # When: The ordinary native backward preparation projects every declared artifact.
    _assert_native_projection("bf16")
    # Then: Input gradients retain bf16 stores while primary gradients retain fp32 words.


def _refusal(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> Int32:
    try:
        _ = prepare_backward(request, inputs)
    except error:
        return error.exit_code()
    return -1


def _tampered_target_refusal[
    refusal: def(EngineRequest, List[RunnerInputPayload]) thin raises -> Int32
]() raises -> Int32:
    var inputs = _inputs(True)
    var request = _backward_request("fp32", inputs)
    inputs[2]._bytes[0] ^= UInt8(1)
    return refusal(request, inputs)


def _target_failure_exit_codes[
    refusal: def(EngineRequest, List[RunnerInputPayload]) thin raises -> Int32
]() raises -> Tuple[Int32, Int32]:
    var cases = _target_failure_cases()
    return (
        refusal(cases.missing_request, cases.missing),
        refusal(cases.nonfinite_request, cases.nonfinite),
    )


def test_should_authenticate_before_numerical_backward_when_input_bytes_change() raises:
    # Given: An admitted request whose target bytes changed after its retained identity was captured.
    # When: The ordinary source adapter checks the complete immutable input snapshots.
    var exit_code = _tampered_target_refusal[_refusal]()
    # Then: It returns IO/authentication exit four, before any graph execution.
    assert_equal(exit_code, Int32(4))


def test_should_distinguish_usage_from_numerical_failure_when_target_is_missing_or_nonfinite() raises:
    # Given: One caller-role error and one structurally valid target carrying an infinity.
    # When: The current role and finite boundaries are reached separately.
    var codes = _target_failure_exit_codes[_refusal]()
    # Then: Usage exit two and numerical exit three are never collapsed.
    assert_equal(codes[0], Int32(2))
    assert_equal(codes[1], Int32(3))


def _assert_backward_snapshot_provenance(
    json: String,
    outputs: List[RunnerOutputPayload],
    inputs: List[RunnerInputPayload],
) raises:
    """The inline gradient snapshot binds the output and target, no update."""
    assert_equal(json.find('"producer_verb":"backward"') >= 0, True)
    assert_equal(json.find('"type":"gradient_snapshot_v1"') >= 0, True)
    assert_equal(
        json.find('"sha256":"' + _hash(outputs[0].bytes()) + '"') >= 0, True
    )
    assert_equal(
        json.find('"sha256":"' + inputs[2].reference().sha256() + '"') >= 0,
        True,
    )
    assert_equal(json.find('"update_evidence":null') >= 0, True)


def test_should_prepare_current_snapshot_and_success_report_when_backward_artifacts_are_complete() raises:
    # Given: Actual native source artifacts and explicitly labelled codec-only producer facts.
    var inputs = _inputs(True)
    var request = _backward_request("bf16", inputs)
    var producer_value = _value(_fixture())
    var prepared: PreparedGraphArtifacts
    try:
        var producer = admit_mojo_snapshot_producer(producer_value)
        prepared = prepare_backward_artifacts(
            request,
            inputs,
            producer^,
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
        )
    except _:
        raise Error("unexpected_complete_backward_preparation_refusal")
    var outputs = prepared.outputs()
    var digest = _hash(request._source_snapshot())
    var provenance: RunnerJsonValue
    # When: Complete native backward outputs and the operation-owned inline snapshot join one report.
    try:
        var bytes = encode_success_report(
            request, digest, outputs, prepared.provenance()
        )
        provenance = _parse_canonical_report(bytes).provenance.copy()
    except _:
        raise Error("unexpected_complete_backward_report_refusal")
    var provenance_bytes: List[UInt8]
    try:
        provenance_bytes = _canonicalize_json_value(provenance)
    except _:
        raise Error("unexpected_complete_backward_provenance_refusal")
    # Then: Declared order and exact target/output content identities are bound without update claims.
    var json = String(from_utf8=provenance_bytes)
    assert_equal(outputs[0].declaration().name(), "gradient_snapshot")
    assert_equal(outputs[1].declaration().name(), "backward_output")
    _assert_backward_snapshot_provenance(json, outputs, inputs)


def _admitted_producer() raises -> MojoSnapshotProducerIdentity:
    var producer_value = _value(_fixture())
    try:
        return admit_mojo_snapshot_producer(producer_value)
    except error:
        raise Error("unexpected_producer_refusal:" + error.message())


def test_should_require_paired_bindings_when_backward_outputs_publish() raises:
    # Given: Completed native reverse authority and an unpaired producer fact.
    var inputs = _inputs(True)
    var request = _backward_request("fp32", inputs)
    var engine = _scalar_engine()
    var reverse = _expected_reverse[DType.float32]()
    var producer = _admitted_producer()
    var refusal = String("")
    # When: Backward publication receives producer without versions.
    try:
        var encoded = encode_model_backward_packs(
            reverse, [UInt64(1), UInt64(1)]
        )
        _ = publish_backward_outputs(
            request,
            inputs,
            engine,
            inputs[1].reference(),
            encoded,
            Optional(producer^),
            Optional[SnapshotConsumedVersions](),
            "gradient_snapshot_digest_failed",
        )
    except error:
        refusal = error.message()
    # Then: The unpaired binding refuses with the canonical usage identifier.
    assert_equal(
        refusal, "backward_producer_and_decision_bindings_must_be_paired"
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
