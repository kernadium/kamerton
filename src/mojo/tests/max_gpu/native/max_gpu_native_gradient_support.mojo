"""Authenticated initial artifacts and independent ordinary gradient fixtures."""

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
)
from kamerton_mojo.configuration.serialization import (
    serialize_configuration,
)
from kamerton_mojo.runner.backward.backward_preparation import (
    prepare_backward_artifacts,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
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
)
from tests.graph.graph_forward_support import (
    _workload,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _add,
)
from tests.max_gpu.training.max_gpu_training_phase_support import (
    _phase_configuration,
    _phase_tensor,
)
from tests.ordinary.ordinary_initialization_tests import (
    _configuration,
    _outputs,
    _init_request,
)
from tests.optimizer.state.optimizer_state_create_support import (
    _optimizer_configuration,
)
from tests.optimizer.state.optimizer_state_load_support import (
    _hash,
)
from tests.runner.runner_dispatch_test_support import (
    _parse,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _fixture,
    _value,
)


@fieldwise_init
struct _OptimizerInitialArtifacts(Movable):
    var outputs: List[RunnerOutputPayload]
    var configuration_bytes: List[UInt8]
    var source_configuration_bytes: List[UInt8]


@fieldwise_init
struct _NativeGradientFixture(Movable):
    var initialization: _OptimizerInitialArtifacts
    var request: EngineRequest
    var graph_inputs: List[RunnerInputPayload]
    var input: RunnerInputPayload
    var target: RunnerInputPayload


@fieldwise_init
struct _IndependentGradientEvidence(Movable):
    var gradient: List[UInt8]
    var report: List[UInt8]


def _producer() raises -> MojoSnapshotProducerIdentity:
    var value = _value(_fixture())
    try:
        return admit_mojo_snapshot_producer(value)
    except _:
        raise Error("unexpected_optimizer_producer_fixture_refusal")


def _decisions() -> SnapshotConsumedVersions:
    return SnapshotConsumedVersions(
        '{"graph":"unit_graph_v1"}',
        '{"tensorpack":"kamerton:tensorpack:1.0"}',
        '{"engine":"kamerton:engine_protocol:1.0"}',
    )


def _authenticated(request: EngineRequest) raises -> EngineRequest:
    var bytes: List[UInt8]
    try:
        bytes = _canonical_request_bytes(request)
    except _:
        raise Error("unexpected_optimizer_request_fixture_encoding_refusal")
    return _parse(String(from_utf8=bytes))


def _optimizer_initial_artifacts(
    variant: String,
    mode: String,
) raises -> _OptimizerInitialArtifacts:
    var initial_configuration = _configuration(True)
    initial_configuration._optimizer = Optional(
        _optimizer_configuration(variant)
    )
    var configuration = _phase_configuration(
        initial_configuration.model_configuration(),
        _workload(),
        initial_configuration._optimizer.value(),
        mode,
    )
    var initial_outputs: List[RunnerOutputPayload]
    try:
        initial_outputs = prepare_initialization(
            initial_configuration,
            AuthenticatedInitializationInput(1),
            _outputs(True),
        )
    except _:
        raise Error("unexpected_optimizer_initialization_fixture_refusal")
    var configuration_bytes: List[UInt8]
    var source_configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
        source_configuration_bytes = serialize_configuration(
            initial_configuration
        )
    except _:
        raise Error("unexpected_optimizer_configuration_fixture_refusal")
    return _OptimizerInitialArtifacts(
        initial_outputs^, configuration_bytes^, source_configuration_bytes^
    )


def _native_gradient_fixture(
    variant: String, mode: String
) raises -> _NativeGradientFixture:
    var initialization = _optimizer_initial_artifacts(variant, mode)
    var request = _parse(_init_request(True))
    request._configuration = _value(
        String(from_utf8=initialization.configuration_bytes)
    )
    request._requested_execution._compute_dtype = mode
    request._requested_execution._storage_dtype = mode
    request._verb = "backward"
    request._request_id = "independent-ordinary-gradient-producer"
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var graph_inputs = List[RunnerInputPayload]()
    for index in range(len(initialization.outputs)):
        if (
            initialization.outputs[index].declaration().name()
            == "initial_parameters"
        ):
            _add(
                request,
                graph_inputs,
                "parameters",
                initialization.outputs[index].bytes(),
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
            )
    var input = _phase_tensor(
        "input", [Float32(1), Float32(-0.5)], [UInt64(1), UInt64(2)]
    )
    var target = _phase_tensor(
        "target", [Float32(0), Float32(0)], [UInt64(1), UInt64(2)]
    )
    for role in ["input", "target"]:
        ref payload = input if role == "input" else target
        _add(
            request,
            graph_inputs,
            role,
            payload.bytes(),
            payload.reference().contract_id(),
            payload.reference().media_type(),
        )
    for role in ["gradient_snapshot", "backward_output"]:
        request._expected_outputs.append(
            OutputDeclaration(
                role,
                "kamerton:tensorpack:1.0",
                "application/vnd.kamerton.tensorpack.v1",
                role + ".stpk",
            )
        )
    request = _authenticated(request)
    return _NativeGradientFixture(
        initialization^, request^, graph_inputs^, input^, target^
    )


def _produce_independent_gradient(
    fixture: _NativeGradientFixture,
) raises -> _IndependentGradientEvidence:
    var graph: PreparedGraphArtifacts
    var producer = _producer()
    try:
        graph = prepare_backward_artifacts(
            fixture.request, fixture.graph_inputs, producer^, _decisions()
        )
    except _:
        raise Error(
            "unexpected_independent_optimizer_gradient_production_refusal"
        )
    var request_sha = _hash(fixture.request._source_snapshot())
    var report: List[UInt8]
    try:
        report = encode_success_report(
            fixture.request, request_sha, graph.outputs(), graph.provenance()
        )
    except _:
        raise Error("unexpected_optimizer_gradient_report_fixture_refusal")
    var gradient = graph.outputs()[0].bytes()
    return _IndependentGradientEvidence(gradient^, report^)
