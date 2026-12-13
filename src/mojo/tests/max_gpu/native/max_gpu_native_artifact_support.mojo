"""Owned native artifact request fixtures and exact initial role remapping."""

from std.collections import List
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest
from tests.optimizer.state.optimizer_state_load_support import _hash
from std.testing import assert_equal
from kamerton_mojo.configuration import (
    plan_parameter_shapes,
    ConfigurationRecord,
    ModelConfiguration,
    ParameterShapePlan,
)
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.state import (
    capture_parameters,
    load_state as load_parameters,
    EngineStateArtifact,
)
from kamerton_mojo.optimizer import (
    load_state,
    OptimizerStateArtifactPayloads,
    OptimizerStateAndLedger,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_json import field, text
from kamerton_mojo.runner.types import RunnerJsonValue
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.tensorpack import ResourceBudget, TensorPack
from tests.tensorpack.tensorpack_support import (
    _read_admitted,
    _records_admitted,
    _find_admitted,
)


@fieldwise_init
struct _NativeArtifactFixture(Movable):
    var request: EngineRequest
    var inputs: List[RunnerInputPayload]


def _add(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    role: String,
    bytes: List[UInt8],
    contract: String,
    media: String,
) raises:
    var reference = ArtifactReference(
        role, contract, media, role + ".bin", String(len(bytes)), _hash(bytes)
    )
    request._inputs.append(reference)
    inputs.append(RunnerInputPayload(reference, bytes.copy()))


def _append_initialized_artifacts(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    initial: List[RunnerOutputPayload],
) raises:
    for index in range(len(initial)):
        var declaration = initial[index].declaration()
        var role = declaration.name()
        if role == "initial_parameters":
            role = "parameters"
        elif role == "initial_optimizer_state":
            role = "optimizer_state"
        elif role == "initial_optimizer_state_tensorpack":
            role = "optimizer_state_tensorpack"
        elif role == "initial_neuron_reset_ledger":
            role = "neuron_reset_ledger"
        _add(
            request,
            inputs,
            role,
            initial[index].bytes(),
            declaration.contract_id(),
            declaration.media_type(),
        )


def _assert_native_replay(
    request: EngineRequest,
    actual: List[RunnerOutputPayload],
    repeated: List[RunnerOutputPayload],
) raises:
    """Same-route repeatability and declared identities, not numerical accuracy."""
    var declarations = request.expected_outputs()
    assert_equal(len(actual), len(declarations))
    assert_equal(len(repeated), len(declarations))
    for index in range(len(declarations)):
        var declared = declarations[index]
        for output in [actual[index].copy(), repeated[index].copy()]:
            var identity = output.declaration()
            assert_equal(identity.name(), declared.name())
            assert_equal(identity.contract_id(), declared.contract_id())
            assert_equal(identity.media_type(), declared.media_type())
            assert_equal(identity.path(), declared.path())
        assert_equal(actual[index].bytes(), repeated[index].bytes())


def _native_output_pack(
    output: RunnerOutputPayload, record_count: UInt32
) raises -> TensorPack:
    var bytes = output.bytes()
    var pack = _read_admitted(
        bytes,
        _hash(bytes),
        ResourceBudget(UInt64(len(bytes)), record_count, UInt64(len(bytes))),
    )
    assert_equal(UInt32(len(_records_admitted(pack))), record_count)
    return pack^


def _assert_native_record(
    pack: TensorPack, name: String, dimensions: List[UInt64], dtype: String
) raises:
    var record = _find_admitted(pack, name)
    assert_equal(record.shape(), dimensions)
    assert_equal(record.element_data_type().identifier(), dtype)


def _assert_native_publication(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    actual: PreparedGraphArtifacts,
    configuration_bytes: List[UInt8],
    source_configuration_bytes: List[UInt8],
    train_step: Bool,
) raises:
    """Authenticate the actual route's artifact state, not another route's values."""
    var configuration = _native_configuration(request)
    var model = configuration.model_configuration()
    var outputs = actual.outputs()
    var after = _native_publication_after(actual, train_step)
    var offset = 3 if train_step else 0
    var parameters = outputs[offset].bytes()
    var captured = _native_parameter_capture(
        model, parameters, UInt64(len(parameters)), _hash(parameters)
    )
    var initial: RunnerInputPayload
    try:
        initial = _payload(inputs, "parameters")
    except _:
        raise Error("native_initial_parameters_refused")
    var prior = _native_parameter_capture(
        model,
        initial.bytes(),
        UInt64(len(initial.bytes())),
        initial.reference().sha256(),
    )
    assert_equal(
        captured.parameter_fingerprint_sha256()
        == prior.parameter_fingerprint_sha256(),
        False,
    )
    # Preserve actual authenticated phase freshness, never replace it by the
    # parameter fingerprint or a CPU candidate's generation.
    _adopt_native_generation(
        captured, parameters, _native_text(after, "parameter_generation_id")
    )
    var source = _EngineParameterSource(captured^)
    var descriptor = outputs[offset + 1].bytes()
    var payloads: OptimizerStateArtifactPayloads
    try:
        payloads = OptimizerStateArtifactPayloads(
            descriptor, outputs[offset + 2].bytes(), outputs[offset + 3].bytes()
        )
    except _:
        raise Error("native_optimizer_payload_capture_refused")
    var candidate = _load_native_optimizer(
        configuration,
        source,
        payloads,
        _hash(configuration_bytes),
    )
    assert_equal(
        candidate.parameter_generation_id(),
        _native_text(after, "parameter_generation_id"),
    )
    assert_equal(candidate.update_count(), UInt64(1))
    var source_sha: String
    try:
        source_sha = candidate.source_configuration_sha256()
    except _:
        raise Error("native_source_configuration_refused")
    assert_equal(source_sha, _hash(source_configuration_bytes))
    if train_step:
        _assert_native_training_shapes(request, outputs)


def _native_publication_after(
    actual: PreparedGraphArtifacts, train_step: Bool
) raises -> RunnerJsonValue:
    var provenance = actual.provenance().value().copy()
    var after = _native_field(
        _native_field(provenance, "update_evidence"), "after"
    )
    var outputs = actual.outputs()
    var offset = 3 if train_step else 0
    var roles = [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ]
    for index in range(len(roles)):
        var identity = _native_field(after, roles[index])
        var declaration = outputs[offset + index].declaration()
        var bytes = outputs[offset + index].bytes()
        assert_equal(declaration.name(), "next_" + roles[index])
        assert_equal(_native_text(identity, "name"), declaration.name())
        assert_equal(
            _native_text(identity, "contract_id"), declaration.contract_id()
        )
        assert_equal(
            _native_text(identity, "media_type"), declaration.media_type()
        )
        assert_equal(_native_text(identity, "byte_count"), String(len(bytes)))
        assert_equal(_native_text(identity, "sha256"), _hash(bytes))
    return after.copy()


def _assert_native_training_shapes(
    request: EngineRequest, outputs: List[RunnerOutputPayload]
) raises:
    var configuration = _native_configuration(request)
    var model = configuration.model_configuration()
    var workload = configuration._workload.value()
    var compute = configuration._execution.compute_data_type().identifier()
    var output = _read_admitted(
        outputs[0].bytes(),
        _hash(outputs[0].bytes()),
        ResourceBudget(UInt64(1 << 27), 1, UInt64(1 << 27)),
    )
    assert_equal(len(_records_admitted(output)), 1)
    var prediction = _find_admitted(output, "output")
    assert_equal(
        prediction.shape(),
        [UInt64(workload.batch_size()), UInt64(model.output_width())],
    )
    assert_equal(prediction.element_data_type().identifier(), compute)
    var backward = _read_admitted(
        outputs[1].bytes(),
        _hash(outputs[1].bytes()),
        ResourceBudget(UInt64(1 << 27), 2, UInt64(1 << 27)),
    )
    assert_equal(len(_records_admitted(backward)), 2)
    var input_gradient = _find_admitted(backward, "input_gradient")
    assert_equal(
        input_gradient.shape(),
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
    )
    assert_equal(input_gradient.element_data_type().identifier(), compute)
    var loss = _find_admitted(backward, "loss")
    assert_equal(loss.shape(), List[UInt64]())
    assert_equal(loss.element_data_type().identifier(), "fp32")
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except _:
        raise Error("native_parameter_plan_refused")
    var gradient = _read_admitted(
        outputs[2].bytes(),
        _hash(outputs[2].bytes()),
        ResourceBudget(
            UInt64(1 << 27),
            UInt32(plan.descriptor_count()),
            UInt64(1 << 27),
        ),
    )
    assert_equal(
        UInt64(len(_records_admitted(gradient))),
        UInt64(plan.descriptor_count()),
    )
    for index in range(Int(plan.descriptor_count())):
        var name: String
        var dimensions: List[UInt64]
        try:
            var descriptor = plan.descriptor_at(Int64(index))
            name = descriptor.canonical_name()
            dimensions = descriptor.shape().dimensions()
        except _:
            raise Error("native_gradient_descriptor_refused")
        var record = _find_admitted(gradient, name)
        assert_equal(record.shape(), dimensions)
        assert_equal(record.element_data_type().identifier(), "fp32")


def _native_configuration(request: EngineRequest) raises -> ConfigurationRecord:
    try:
        return _admit_configuration(request)
    except _:
        raise Error("native_configuration_refused")


def _native_parameter_capture(
    model: ModelConfiguration, bytes: List[UInt8], count: UInt64, digest: String
) raises -> InitializedEngine:
    try:
        return capture_parameters(model, bytes, count, digest)
    except _:
        raise Error("native_parameter_capture_refused")


def _adopt_native_generation(
    mut captured: InitializedEngine, bytes: List[UInt8], generation: String
) raises:
    var digest = _hash(bytes)
    var fingerprint = captured.parameter_fingerprint_sha256()
    try:
        var artifact = EngineStateArtifact(
            UInt64(len(bytes)), digest, generation, fingerprint
        )
        load_parameters(captured, bytes, artifact)
    except _:
        raise Error("native_parameter_generation_refused")


def _load_native_optimizer(
    configuration: ConfigurationRecord,
    source: _EngineParameterSource,
    payloads: OptimizerStateArtifactPayloads,
    configuration_sha: String,
) raises -> OptimizerStateAndLedger:
    var descriptor = payloads.descriptor_bytes()
    var digest = _hash(descriptor)
    try:
        return load_state(
            configuration._optimizer.value(),
            configuration._model,
            configuration._execution,
            configuration_sha,
            source,
            payloads,
            UInt64(len(descriptor)),
            digest,
        )
    except _:
        raise Error("native_optimizer_publication_refused")


def _native_field(
    value: RunnerJsonValue, name: String
) raises -> RunnerJsonValue:
    try:
        return field(value, name)
    except _:
        raise Error("native_provenance_member_refused:" + name)


def _native_text(value: RunnerJsonValue, name: String) raises -> String:
    try:
        return text(field(value, name))
    except _:
        raise Error("native_provenance_text_refused:" + name)
