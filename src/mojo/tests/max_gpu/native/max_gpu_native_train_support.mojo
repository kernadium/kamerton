"""Native two-step train request construction and terminal evidence checks."""

from std.testing import (
    assert_equal,
)
from kamerton_mojo.configuration.serialization import (
    serialize_configuration,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.train.train_preparation import (
    prepare_train_artifacts,
)
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    field,
    text,
    array,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from tests.graph.graph_forward_support import (
    _workload,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _phase_configuration,
    _phase_tensor,
)
from tests.ordinary.ordinary_initialization_tests import (
    _prepared,
    _init_request,
    _configuration,
)
from tests.runner.runner_dispatch_test_support import (
    _append_output_declarations,
    _parse,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
    _add,
    _append_initialized_artifacts,
)


def _append_train_step_inputs(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    late_overflow: Bool,
) raises:
    for index in range(2):
        var spelling = "00000000" if index == 0 else "00000001"
        var input = _phase_tensor(
            "input", [Float32(1.0), Float32(-0.5)], [UInt64(1), UInt64(2)]
        )
        var target_values: List[Float32] = [Float32(0), Float32(0)]
        if late_overflow and index == 1:
            target_values = [Float32.MAX, Float32.MAX]
        var target = _phase_tensor(
            "target", target_values, [UInt64(1), UInt64(2)]
        )
        _add(
            request,
            inputs,
            "step_" + spelling + "_input",
            input.bytes(),
            input.reference().contract_id(),
            input.reference().media_type(),
        )
        _add(
            request,
            inputs,
            "step_" + spelling + "_target",
            target.bytes(),
            target.reference().contract_id(),
            target.reference().media_type(),
        )


def _append_train_output_declarations(mut request: EngineRequest):
    _append_output_declarations(
        request,
        [
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
        path_prefix="outputs/",
        binary_extension=".bin",
        json_extension=".bin",
    )


def _native_train_fixture(
    compute: String,
    late_overflow: Bool,
    cpu: Bool,
) raises -> _NativeArtifactFixture:
    # This CPU logical configuration is an authenticated private fixture only;
    # this explicit MAX composition never supplies a public resolved-route claim.
    var request = _parse(_init_request(True))
    var initial_configuration = _configuration(True)
    var optimizer = initial_configuration._optimizer.value()
    var model = initial_configuration.model_configuration()
    var configuration = _phase_configuration(
        model, _workload(), optimizer, compute
    )
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise Error("native_train_configuration_fixture_refused")
    request._configuration = _value(String(from_utf8=configuration_bytes))
    request._requested_execution._compute_dtype = compute
    request._requested_execution._storage_dtype = compute
    request._verb = "train"
    request._request_id = (
        "private-native-cpu-train" if cpu else "private-native-max-train"
    )
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    var initial = _prepared(True)
    _append_initialized_artifacts(request, inputs, initial)
    var freeze = List[UInt8]()
    for byte in String('{"frozen_cohort_ordinals":[]}').as_bytes():
        freeze.append(byte)
    _add(
        request,
        inputs,
        "freeze_selection",
        freeze,
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
    _append_train_step_inputs(request, inputs, late_overflow)
    _append_train_output_declarations(request)
    var request_bytes: List[UInt8]
    try:
        request_bytes = _canonical_request_bytes(request)
    except _:
        raise Error("native_train_request_fixture_refused")
    request = _parse(String(from_utf8=request_bytes))
    return _NativeArtifactFixture(request^, inputs^)


def _exercise_native_train(
    compute: String, late_overflow: Bool = False, cpu: Bool = False
) raises:
    var fixture = _native_train_fixture(compute, late_overflow, cpu)
    var target = Optional(
        ExecutionTarget.cpu() if cpu else ExecutionTarget.max_gpu()
    )
    if late_overflow:
        var refused = False
        var exit_code = Int32(0)
        try:
            _ = prepare_train_artifacts(fixture.request, fixture.inputs, target)
        except error:
            refused = True
            exit_code = error.exit_code()
        assert_equal(refused, True)
        assert_equal(exit_code, Int32(3))
        return
    var prepared: PreparedGraphArtifacts
    var step_count: Int
    var first_ordinal: String
    var second_ordinal: String
    var update_count: String
    try:
        prepared = prepare_train_artifacts(
            fixture.request, fixture.inputs, target
        )
        var provenance = prepared.provenance().value().copy()
        var steps = array(field(provenance, "train_steps"))
        step_count = len(steps)
        first_ordinal = text(field(steps[0], "step_ordinal"))
        second_ordinal = text(field(steps[1], "step_ordinal"))
        update_count = text(
            field(
                field(field(provenance, "update_evidence"), "after"),
                "update_count",
            )
        )
    except error:
        raise Error("native_train_composition_refused:" + error.message())
    assert_equal(len(prepared.outputs()), 4)
    assert_equal(step_count, 2)
    assert_equal(first_ordinal, "00000000")
    assert_equal(second_ordinal, "00000001")
    assert_equal(update_count, "2")
