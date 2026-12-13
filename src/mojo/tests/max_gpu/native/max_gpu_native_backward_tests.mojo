"""Actual MAX ordinary backward outputs and current inline snapshot joins."""

from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.configuration import (
    plan_parameter_shapes,
    ParameterShapePlan,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.backward.backward_preparation import (
    prepare_backward_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
)
from kamerton_mojo.runner.report.report_production import (
    encode_success_report,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
    admit_mojo_snapshot_producer,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from tests.ordinary.ordinary_backward_tests import (
    _assert_backward_snapshot_provenance,
    _backward_request,
    _tampered_target_refusal,
    _target_failure_exit_codes,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _assert_native_record,
    _assert_native_replay,
    _native_configuration,
    _native_output_pack,
)
from tests.ordinary.ordinary_forward_tests import _inputs, _payload
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.tensor_view_support import _contiguous, _data_type
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)
from tests.runner.runner_dispatch_test_support import _parse
from tests.runner.runner_tensor_artifacts_tests import _encode


def _actual(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> PreparedGraphArtifacts:
    # Codec-only producer fixture is labelled as such; never a retained build claim.
    var value = _value(_fixture())
    try:
        return prepare_backward_artifacts(
            request,
            inputs,
            admit_mojo_snapshot_producer(value),
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
            Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        raise Error("unexpected_max_backward_refusal:" + error.message())


def _assert_backward_shapes(
    request: EngineRequest, outputs: List[RunnerOutputPayload]
) raises:
    var configuration = _native_configuration(request)
    var workload = configuration._workload.value()
    var model = configuration.model_configuration()
    var backward = _native_output_pack(outputs[1], 2)
    _assert_native_record(
        backward,
        "input_gradient",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        configuration._execution.compute_data_type().identifier(),
    )
    _assert_native_record(backward, "loss", [], "fp32")
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("native_backward_parameter_plan_refused")
    var gradients = _native_output_pack(
        outputs[0], UInt32(plan.descriptor_count())
    )
    for index in range(Int(plan.descriptor_count())):
        var name: String
        var dimensions: List[UInt64]
        try:
            var descriptor = plan.descriptor_at(Int64(index))
            name = descriptor.canonical_name()
            dimensions = descriptor.shape().dimensions()
        except _:
            raise Error("native_backward_gradient_descriptor_refused")
        _assert_native_record(gradients, name, dimensions, "fp32")


def _exercise(mode: String) raises:
    var inputs = _inputs(True)
    var request = _backward_request(mode, inputs)
    var actual = _actual(request, inputs)
    var outputs = actual.outputs()
    var repeated = _actual(request, inputs)
    assert_equal(len(outputs), 2)
    _assert_native_replay(request, outputs, repeated.outputs())
    _assert_backward_shapes(request, outputs)
    var provenance: RunnerJsonValue
    var provenance_bytes: List[UInt8]
    var request_sha = _hash(request._source_snapshot())
    try:
        var bytes = encode_success_report(
            request, request_sha, outputs, actual.provenance()
        )
        var report = _parse_canonical_report(bytes)
        provenance = report.provenance.copy()
    except _:
        raise Error("unexpected_max_backward_snapshot_report_refusal")
    try:
        provenance_bytes = _canonicalize_json_value(provenance)
    except _:
        raise Error("unexpected_max_backward_provenance_encoding_refusal")
    var json = String(from_utf8=provenance_bytes)
    _assert_backward_snapshot_provenance(json, outputs, inputs)


def test_should_prepare_backward_and_snapshot_when_max_request_uses_fp32() raises:
    # Given: The helper authenticates a loss-bearing fp32 backward request.
    # When: Actual MAX preparation emits gradients and the inline snapshot join.
    _exercise("fp32")
    # Then: Same-GPU replay, structure and report identities hold; accuracy is not established.


def test_should_prepare_backward_and_snapshot_when_max_request_uses_bf16() raises:
    # Given: The helper authenticates a loss-bearing bf16 backward request.
    # When: Actual MAX preparation emits gradients and the inline snapshot join.
    _exercise("bf16")
    # Then: Same-GPU replay, structure and report identities hold; accuracy is not established.


def _refusal(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises -> Int32:
    var result = Int32(-1)
    var value = _value(_fixture())
    var producer: MojoSnapshotProducerIdentity
    try:
        producer = admit_mojo_snapshot_producer(value)
    except _:
        raise Error("unexpected_max_backward_producer_fixture_refusal")
    try:
        _ = prepare_backward_artifacts(
            request,
            inputs,
            producer^,
            SnapshotConsumedVersions(
                '{"graph":"unit_graph_v1"}',
                '{"tensorpack":"kamerton:tensorpack:1.0"}',
                '{"engine":"kamerton:engine_protocol:1.0"}',
            ),
            Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        result = error.exit_code()
    return result


def test_should_refuse_backward_when_authenticated_target_bytes_change() raises:
    # Given: Target bytes are changed after the backward request binds them.
    # When: Private MAX preparation reauthenticates that snapshot.
    var exit_code = _tampered_target_refusal[_refusal]()
    # Then: The input-authentication exit code wins before execution.
    assert_equal(exit_code, Int32(4))


def test_should_distinguish_target_failures_when_target_is_missing_or_nonfinite() raises:
    # Given: One request omits its target and another retains a nonfinite target.
    # When: Both authenticated requests reach private MAX backward preparation.
    var codes = _target_failure_exit_codes[_refusal]()
    # Then: Missing-role and nonfinite refusals keep distinct exit codes.
    assert_equal(codes[0], Int32(2))
    assert_equal(codes[1], Int32(3))


def test_should_refuse_backward_when_request_selects_deferred_diagnostics() raises:
    # Given: A canonical backward request adds a deferred diagnostic output.
    var inputs = _inputs(True)
    var request = _backward_request("fp32", inputs)
    var bytes: List[UInt8] = [UInt8(123), UInt8(125)]
    var reference = ArtifactReference(
        "diagnostic_capture_selection",
        "kamerton:engine_protocol:1.0",
        "application/json",
        "selection.json",
        String(len(bytes)),
        _hash(bytes),
    )
    inputs.append(RunnerInputPayload(reference, bytes^))
    request._inputs.append(reference)
    request._expected_outputs.append(
        OutputDeclaration(
            "diagnostic_capture",
            "kamerton:tensorpack:1.0",
            "application/vnd.kamerton.tensorpack.v1",
            "diagnostic.stpk",
        )
    )
    var encoded: List[UInt8]
    try:
        encoded = _canonical_request_bytes(request)
    except _:
        raise Error("unexpected_diagnostic_request_encoding_refusal")
    var authenticated = _parse(String(from_utf8=encoded))
    # When: Private MAX preparation admits the selected output set.
    # Then: The unsupported diagnostic selection is refused before execution.
    assert_equal(_refusal(authenticated, inputs), Int32(1))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
