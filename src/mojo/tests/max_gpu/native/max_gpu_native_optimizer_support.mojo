"""Native request joins, authenticated artifacts and same-route repeats.

Numerical accuracy is not established by these development tests.
"""

from std.testing import (
    assert_equal,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.optimizer.optimizer_preparation import (
    prepare_optimizer_artifacts,
)
from kamerton_mojo.runner.train.training_step_preparation import (
    prepare_training_step_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    field,
    text,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _add,
    _assert_native_publication,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _append_initialized_artifacts,
)
from tests.max_gpu.native.max_gpu_native_gradient_support import (
    _IndependentGradientEvidence,
    _native_gradient_fixture,
    _produce_independent_gradient,
    _producer,
    _decisions,
    _authenticated,
)
from tests.runner.runner_dispatch_test_support import (
    _append_output_declarations,
)


def _append_optimizer_output_declarations(mut request: EngineRequest):
    _append_output_declarations(
        request,
        [
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
        path_prefix="",
        binary_extension=".bin",
        json_extension=".bin",
    )


def _native_apply_inputs(
    mut request: EngineRequest,
    initial_outputs: List[RunnerOutputPayload],
    evidence: _IndependentGradientEvidence,
) raises -> List[RunnerInputPayload]:
    request._verb = "apply-optimizer"
    request._request_id = "private-native-max-graph-free-apply"
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    _append_initialized_artifacts(request, inputs, initial_outputs)
    _add(
        request,
        inputs,
        "gradient_snapshot",
        evidence.gradient,
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    _add(
        request,
        inputs,
        "gradient_snapshot_report",
        evidence.report,
        "kamerton:engine_protocol:1.0",
        "application/json",
    )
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
    _append_optimizer_output_declarations(request)
    return inputs^


def _join_native_train_step_inputs(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    input: RunnerInputPayload,
    target: RunnerInputPayload,
) raises:
    request._verb = "train-step"
    var joined = List[RunnerInputPayload]()
    request._inputs = List[ArtifactReference]()
    for index in range(len(inputs)):
        var role = inputs[index].reference().name()
        if role == "gradient_snapshot" or role == "gradient_snapshot_report":
            continue
        request._inputs.append(inputs[index].reference())
        joined.append(inputs[index].copy())
    for role in ["input", "target"]:
        ref payload = input if role == "input" else target
        _add(
            request,
            joined,
            role,
            payload.bytes(),
            payload.reference().contract_id(),
            payload.reference().media_type(),
        )
    inputs = joined^
    var declarations = request._expected_outputs^
    request._expected_outputs = List[OutputDeclaration]()
    for role in ["output", "backward_output", "gradient_snapshot"]:
        request._expected_outputs.append(
            OutputDeclaration(
                role,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                role + ".stpk",
            )
        )
    for declaration in declarations:
        request._expected_outputs.append(declaration)


def _prepare_native_optimizer_once(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    train_step: Bool,
) raises -> PreparedGraphArtifacts:
    var context = _producer()
    var target = Optional(ExecutionTarget.max_gpu())
    try:
        if train_step:
            return prepare_training_step_artifacts(
                request, inputs, context, _decisions(), target
            )
        return prepare_optimizer_artifacts(
            request, inputs, context, _decisions(), target
        )
    except error:
        raise Error(
            "unexpected_max_ordinary_optimizer_refusal:" + error.message()
        )


def _assert_native_optimizer_result(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    configuration_bytes: List[UInt8],
    source_configuration_bytes: List[UInt8],
    train_step: Bool,
) raises:
    var actual = _prepare_native_optimizer_once(request, inputs, train_step)
    var repeated = _prepare_native_optimizer_once(request, inputs, train_step)
    var count: String
    var snapshots: Int
    var steps: Int
    try:
        var provenance = actual.provenance().value().copy()
        count = text(
            field(
                field(field(provenance, "update_evidence"), "after"),
                "update_count",
            )
        )
        snapshots = len(array(field(provenance, "snapshots")))
        steps = len(array(field(provenance, "train_steps")))
    except error:
        raise Error(
            "unexpected_max_ordinary_optimizer_refusal:" + error.message()
        )
    var outputs = actual.outputs()
    # Repeat this GPU route, never judge against CPU artifact bytes.
    # Structural/authenticated publication checks confer no numerical admission.
    var reference = repeated.outputs()
    assert_equal(len(outputs), 7 if train_step else 4)
    assert_equal(len(reference), len(outputs))
    _assert_native_publication(
        request,
        inputs,
        actual,
        configuration_bytes,
        source_configuration_bytes,
        train_step,
    )
    _assert_native_publication(
        request,
        inputs,
        repeated,
        configuration_bytes,
        source_configuration_bytes,
        train_step,
    )
    for index in range(len(outputs)):
        assert_equal(
            outputs[index].declaration().name(),
            request._expected_outputs[index].name(),
        )
        assert_equal(
            reference[index].declaration().name(),
            outputs[index].declaration().name(),
        )
        assert_equal(outputs[index].bytes(), reference[index].bytes())
    assert_equal(count, "1")
    assert_equal(snapshots, 1 if train_step else 0)
    assert_equal(steps, 0)


def _exercise(
    variant: String,
    mode: String,
    changed: Bool = False,
    train_step: Bool = False,
) raises:
    var fixture = _native_gradient_fixture(variant, mode)
    var evidence = _produce_independent_gradient(fixture)
    var inputs = _native_apply_inputs(
        fixture.request, fixture.initialization.outputs, evidence
    )
    if train_step:
        _join_native_train_step_inputs(
            fixture.request, inputs, fixture.input, fixture.target
        )
    fixture.request = _authenticated(fixture.request)
    if changed:
        inputs[5]._bytes[0] ^= UInt8(1)
        var code = Int32(-1)
        var context = _producer()
        try:
            _ = prepare_optimizer_artifacts(
                fixture.request,
                inputs,
                context,
                _decisions(),
                Optional(ExecutionTarget.max_gpu()),
            )
        except error:
            code = error.exit_code()
        assert_equal(code, Int32(4))
        return
    _assert_native_optimizer_result(
        fixture.request,
        inputs,
        fixture.initialization.configuration_bytes,
        fixture.initialization.source_configuration_bytes,
        train_step,
    )
