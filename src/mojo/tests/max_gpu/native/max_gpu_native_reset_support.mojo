# Keep batchless reset fixture and its stamped PRNG q8 before-image event and
# checkpoint obligations in one cohesive test owner; owner=Mojo
"""Batchless native reset publication and stamped exact reset transitions."""

from std.testing import (
    assert_equal,
)
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
    OptimizerConfiguration,
    AuthenticatedInitializationInput,
    ModelConfiguration,
    GraphParameterRole,
)
from kamerton_mojo.configuration.serialization import (
    serialize_configuration,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization,
)
from kamerton_mojo.runner.reset.reset_preparation import (
    prepare_reset_artifacts,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    admit_reset_event,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.optimizer import (
    OptimizerResetEvent,
    OptimizerResetEventSlice,
    OptimizerResetSelection,
    OptimizerResetCoordinate,
    OptimizerStateArtifactPayloads,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.reset.reset_admission import (
    _intermediate_cohort_ordinal,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_evidence import _slice_hash
from kamerton_mojo.tensorpack import ResourceBudget, TensorRecord
from kamerton_mojo.runner.request.request_identity import (
    _canonical_request_bytes,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
)
from tests.dtype_conversion.dtype_conversion_support import (
    _execution,
)
from tests.graph.graph_forward_support import (
    _model,
)
from tests.max_gpu.reset.max_gpu_reset_authority_support import (
    _reset_model,
)
from tests.max_gpu.training.max_gpu_training_reference_support import (
    _hybrid_configuration,
)
from tests.ordinary.ordinary_initialization_tests import (
    _init_request,
    _outputs,
)
from tests.optimizer.step.optimizer_step_support import (
    _configuration,
)
from tests.runner.runner_dispatch_test_support import (
    _parse,
)
from tests.runner.runner_snapshot_producer_identity_tests import (
    _value,
)
from tests.max_gpu.native.max_gpu_native_artifact_support import (
    _NativeArtifactFixture,
    _add,
    _append_initialized_artifacts,
    _assert_native_replay,
    _native_configuration,
    _native_output_pack,
    _native_parameter_capture,
    _adopt_native_generation,
    _load_native_optimizer,
    _native_text,
)
from tests.byte_support import _u32_le_payload as _material_payload
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.optimizer.reset.optimizer_reset_material_support import (
    _material_values,
)
from tests.tensorpack.tensorpack_support import (
    _read_admitted,
    _records_admitted,
    _find_admitted,
)


def _native_reset_input(
    inputs: List[RunnerInputPayload], role: String
) raises -> RunnerInputPayload:
    try:
        return _payload(inputs, role)
    except _:
        raise Error("native_reset_input_refused:" + role)


def _native_reset_event(
    fixture: _NativeArtifactFixture, outputs: List[RunnerOutputPayload]
) raises -> OptimizerResetEvent:
    var bytes = outputs[4].bytes()
    var payload = RunnerInputPayload(
        ArtifactReference(
            "last_reset_event",
            "kamerton:engine_protocol:1.0",
            "application/json",
            "reset-event.json",
            String(len(bytes)),
            _hash(bytes),
        ),
        bytes^,
    )
    var event: OptimizerResetEvent
    try:
        event = admit_reset_event(payload)
    except _:
        raise Error("native_reset_event_refused")
    assert_equal(
        event.action_identity_sha256(),
        _hash(fixture.request._source_snapshot()),
    )
    assert_equal(event.parameter_seed(), _parameter_seed_identity(UInt64(1)))
    assert_equal(event.selected_slice_count(), UInt64(1))
    assert_equal(
        event.pre_generation_ledger_sha256(),
        _native_reset_input(fixture.inputs, "neuron_reset_ledger")
        .reference()
        .sha256(),
    )
    assert_equal(
        event.post_generation_ledger_sha256(), _hash(outputs[3].bytes())
    )
    assert_equal(
        event.initialization_event_identity_sha256(),
        _native_reset_input(fixture.inputs, "initialization_record")
        .reference()
        .sha256(),
    )
    var descriptor = _value(
        String(
            from_utf8=_native_reset_input(
                fixture.inputs, "optimizer_state"
            ).bytes()
        )
    )
    assert_equal(
        event.pre_parameter_generation_id(),
        _native_text(descriptor, "parameter_generation_id"),
    )
    assert_equal(
        event.post_parameter_generation_id()
        == event.pre_parameter_generation_id(),
        False,
    )
    return event^


def _assert_reset_parameter_payload(
    prior: TensorRecord,
    actual: TensorRecord,
    model: ModelConfiguration,
    selected: OptimizerResetEventSlice,
) raises:
    assert_equal(actual.shape(), prior.shape())
    assert_equal(actual.element_data_type().identifier(), "fp32")
    var expected = prior.payload()
    var name = prior.name()
    if (
        name == "blocks.00000000.up_projection.weight"
        or name == "blocks.00000000.gate_projection.weight"
        or name == "blocks.00000000.down_projection.weight"
    ):
        var down = name == "blocks.00000000.down_projection.weight"
        var role = (
            GraphParameterRole.block_down_projection_weight if down else GraphParameterRole.block_up_projection_weight
        )
        var material_sha = (
            selected.down_projection_column_sha256() if down else selected.up_projection_row_sha256()
        )
        if name == "blocks.00000000.gate_projection.weight":
            role = GraphParameterRole.block_gate_projection_weight
            material_sha = selected.gate_projection_row_sha256()
        var words = _material_values(
            model,
            AuthenticatedInitializationInput(1),
            role,
            selected.selection(),
        )
        var material = _material_payload(words)
        var event_sha: String
        try:
            # Event digests bind the stamped slice domain, name, fp32 and extent;
            # the material-provider's raw payload digest is a different identity.
            event_sha = _slice_hash(name, words)
        except _:
            raise Error("native_reset_slice_event_identity_refused")
        assert_equal(event_sha, material_sha)
        var coordinate = Int(
            selected.selection().coordinate().intermediate_index()
        )
        for byte_index in range(len(material)):
            # PRNG row: [coordinate, model_index]; down column: [model_index, coordinate].
            var offset = coordinate * Int(model.model_width()) * 4 + byte_index
            if down:
                offset = (
                    (byte_index // 4) * Int(model.intermediate_width())
                    + coordinate
                ) * 4 + byte_index % 4
            expected[offset] = material[byte_index]
    assert_equal(actual.payload(), expected)


def _assert_native_reset_transition(
    fixture: _NativeArtifactFixture, outputs: List[RunnerOutputPayload]
) raises:
    var event = _native_reset_event(fixture, outputs)
    var configuration = _native_configuration(fixture.request)
    var model = configuration.model_configuration()
    var selected: OptimizerResetEventSlice
    var expected_selection: OptimizerResetSelection
    try:
        selected = event.selected_slice_at(0)
        var coordinate = OptimizerResetCoordinate(0, 1)
        expected_selection = OptimizerResetSelection(
            coordinate, _intermediate_cohort_ordinal(model, coordinate), 1
        )
    except _:
        raise Error("native_reset_selection_refused")
    assert_equal(selected.selection() == expected_selection, True)
    var initial = _native_reset_input(fixture.inputs, "parameters")
    var prior = _read_admitted(
        initial.bytes(),
        initial.reference().sha256(),
        ResourceBudget(UInt64(1 << 27), 32, UInt64(1 << 27)),
    )
    var records = _records_admitted(prior)
    var actual = _native_output_pack(outputs[0], UInt32(len(records)))
    for index in range(len(records)):
        _assert_reset_parameter_payload(
            records[index],
            _find_admitted(actual, records[index].name()),
            model,
            selected,
        )
    # This authenticated initialization fixture has zero moments, unit beta
    # products and count zero. Reset preserves those exact values/bytes, including
    # touched q8 blocks; unchanged bytes are a before-image law, not a CPU result.
    assert_equal(
        outputs[2].bytes(),
        _native_reset_input(
            fixture.inputs, "optimizer_state_tensorpack"
        ).bytes(),
    )
    _assert_native_reset_checkpoint(fixture, outputs, event)


def _assert_native_reset_checkpoint(
    fixture: _NativeArtifactFixture,
    outputs: List[RunnerOutputPayload],
    event: OptimizerResetEvent,
) raises:
    var configuration = _native_configuration(fixture.request)
    var model = configuration.model_configuration()
    var captured = _native_parameter_capture(
        model,
        outputs[0].bytes(),
        UInt64(len(outputs[0].bytes())),
        _hash(outputs[0].bytes()),
    )
    _adopt_native_generation(
        captured, outputs[0].bytes(), event.post_parameter_generation_id()
    )
    var source = _EngineParameterSource(captured^)
    var state_payloads: OptimizerStateArtifactPayloads
    var configuration_bytes: List[UInt8]
    try:
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise Error("native_reset_configuration_capture_refused")
    try:
        state_payloads = OptimizerStateArtifactPayloads(
            outputs[1].bytes(), outputs[2].bytes(), outputs[3].bytes()
        )
    except _:
        raise Error("native_reset_checkpoint_capture_refused")
    var state = _load_native_optimizer(
        configuration, source, state_payloads, _hash(configuration_bytes)
    )
    assert_equal(
        state.parameter_generation_id(), event.post_parameter_generation_id()
    )
    assert_equal(
        state.optimizer_variant().identifier(),
        event.optimizer_variant().identifier(),
    )
    assert_equal(state.update_count(), UInt64(0))
    var ledger: NeuronResetGenerationLedger
    try:
        ledger = state.neuron_reset_generation_ledger()
    except _:
        raise Error("native_reset_ledger_capture_refused")
    assert_equal(ledger.entry_count(), UInt64(1))
    var block: UInt64
    var intermediate: UInt64
    var generation: UInt32
    try:
        var entry = ledger.entry_at(0)
        block = entry.block_number()
        intermediate = entry.intermediate_index()
        generation = entry.neuron_reset_generation()
    except _:
        raise Error("native_reset_ledger_entry_refused")
    assert_equal(block, UInt64(0))
    assert_equal(intermediate, UInt64(1))
    assert_equal(generation, UInt32(1))
    assert_equal(
        ledger.initialization_event_identity_sha256(),
        event.initialization_event_identity_sha256(),
    )


def _append_reset_selection(
    mut request: EngineRequest,
    mut inputs: List[RunnerInputPayload],
    model: ModelConfiguration,
    invalid: Bool,
) raises:
    var selection = List[UInt8]()
    var text = (
        '{"selected_coordinates":[{"block_number":"0","intermediate_index":"'
        + String(model.intermediate_width() if invalid else 1)
        + '"}]}'
    )
    for byte in text.as_bytes():
        selection.append(byte)
    _add(
        request,
        inputs,
        "reset_selection",
        selection,
        "kamerton:engine_protocol:1.0",
        "application/json",
    )


def _append_reset_output_declarations(mut request: EngineRequest):
    for role in [
        "next_parameters",
        "next_optimizer_state",
        "next_optimizer_state_tensorpack",
        "next_neuron_reset_ledger",
        "neuron_reset_event",
    ]:
        var tensor = (
            role == "next_parameters"
            or role == "next_optimizer_state_tensorpack"
        )
        var contract = (
            "kamerton:engine_protocol:1.0" if role
            == "neuron_reset_event" else (
                "kamerton:tensorpack:1.0" if tensor else "kamerton:optimizer_state:1.0"
            )
        )
        request._expected_outputs.append(
            OutputDeclaration(
                role,
                contract,
                "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json",
                "outputs/" + role + ".bin",
            )
        )


def _native_reset_fixture[
    hybrid: Bool
](invalid: Bool) raises -> _NativeArtifactFixture:
    var request = _parse(_init_request(True))
    var model = _reset_model() if hybrid else _model()
    var optimizer = _hybrid_configuration() if hybrid else _configuration()
    var compute = "bf16" if hybrid else "fp32"
    var execution = _execution(compute)
    var configuration: ConfigurationRecord
    var configuration_bytes: List[UInt8]
    try:
        configuration = ConfigurationRecord(
            "kamerton:configuration:1.0",
            model,
            Optional[WorkloadConfiguration](),
            Optional[OptimizerConfiguration](optimizer),
            execution^,
        )
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise Error("native_reset_configuration_fixture_refused")
    request._configuration = _value(String(from_utf8=configuration_bytes))
    request._requested_execution._compute_dtype = compute
    request._requested_execution._storage_dtype = compute
    request._verb = "reset-neurons"
    request._request_id = "private-native-max-reset"
    request._inputs = List[ArtifactReference]()
    request._expected_outputs = List[OutputDeclaration]()
    var inputs = List[RunnerInputPayload]()
    var initial: List[RunnerOutputPayload]
    try:
        initial = prepare_initialization(
            configuration, AuthenticatedInitializationInput(1), _outputs(True)
        )
    except _:
        raise Error("native_reset_initialization_fixture_refused")
    _append_initialized_artifacts(request, inputs, initial)
    _append_reset_selection(request, inputs, model, invalid)
    _append_reset_output_declarations(request)
    var bytes: List[UInt8]
    try:
        bytes = _canonical_request_bytes(request)
    except _:
        raise Error("native_reset_request_fixture_refused")
    request = _parse(String(from_utf8=bytes))
    return _NativeArtifactFixture(request^, inputs^)


def _exercise_native_reset[hybrid: Bool](invalid: Bool = False) raises:
    var fixture = _native_reset_fixture[hybrid](invalid)
    if invalid:
        var exit_code = Int32(0)
        try:
            _ = prepare_reset_artifacts(
                fixture.request,
                fixture.inputs,
                Optional(ExecutionTarget.max_gpu()),
            )
        except error:
            exit_code = error.exit_code()
        assert_equal(exit_code, Int32(2))
        return
    var actual: PreparedGraphArtifacts
    var repeated: PreparedGraphArtifacts
    try:
        actual = prepare_reset_artifacts(
            fixture.request,
            fixture.inputs,
            Optional(ExecutionTarget.max_gpu()),
        )
        repeated = prepare_reset_artifacts(
            fixture.request,
            fixture.inputs,
            Optional(ExecutionTarget.max_gpu()),
        )
    except error:
        raise Error("native_reset_composition_refused:" + error.message())
    var actual_outputs = actual.outputs()
    assert_equal(len(actual_outputs), 5)
    _assert_native_replay(fixture.request, actual_outputs, repeated.outputs())
    _assert_native_reset_transition(fixture, actual_outputs)
    assert_equal(Bool(actual.provenance()), True)
    assert_equal(Bool(repeated.provenance()), True)
