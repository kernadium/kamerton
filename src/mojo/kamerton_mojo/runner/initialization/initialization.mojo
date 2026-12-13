"""Ordinary initialization composition over the existing independent engine and optimizer."""

from std.collections import List

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    OptimizerConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.configuration.serialization import serialize_configuration
from kamerton_mojo.configuration.initialization_input import (
    decode_initialization_input,
)
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.engine.initialization import initialize, InitializedEngine
from kamerton_mojo.engine.state import dump_state as dump_parameters
from kamerton_mojo.optimizer import (
    create_state,
    dump_state,
    OptimizerStateAndLedger,
    OptimizerState,
    OptimizerStateArtifactPayloads,
    NeuronResetGenerationEntry,
    NeuronResetGenerationLedger,
)
from kamerton_mojo.optimizer.state_support.state_tensorpack import (
    _encode_state_tensorpack,
)
from kamerton_mojo.optimizer.state_support.state_factory import _cohort_count
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.initialization.initialization_record import (
    encode_initialization_record,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.request.request_semantics import _matches_output
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)


def prepare_initialization_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    configuration: ConfigurationRecord,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Authenticate seed and prepare artifacts after caller-specific admission."""
    var payload = _payload(inputs, "initialization_input")
    var reference = payload.reference()
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _usage("invalid_initialization_input_byte_count")
    var initialization: AuthenticatedInitializationInput
    try:
        initialization = decode_initialization_input(
            payload.bytes(), count, reference.sha256()
        )
    except _:
        raise _usage("invalid_initialization_input")
    try:
        var outputs = prepare_initialization(
            configuration, initialization, request.expected_outputs()
        )
        return PreparedGraphArtifacts(outputs^, Optional[RunnerJsonValue]())
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())


def _initial_output(
    outputs: List[OutputDeclaration],
    name: String,
    contract: String,
    media: String,
) raises RunnerDispatchError -> OutputDeclaration:
    for declaration in outputs:
        if declaration.name() == name:
            if not _matches_output(declaration, name, contract, media):
                raise RunnerDispatchError.invalid_request
            return declaration
    raise RunnerDispatchError.invalid_request


def _initial_reference(
    declaration: OutputDeclaration, bytes: List[UInt8]
) raises RunnerDispatchError -> ArtifactReference:
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise RunnerDispatchError.invalid_result
    return ArtifactReference(
        declaration.name(),
        declaration.contract_id(),
        declaration.media_type(),
        declaration.path(),
        String(len(bytes)),
        digest,
    )


def prepare_initialization(
    configuration: ConfigurationRecord,
    initialization: AuthenticatedInitializationInput,
    outputs: List[OutputDeclaration],
) raises RunnerDispatchError -> List[RunnerOutputPayload]:
    """Prepare two graph-only or five training artifacts privately, before publication."""
    if configuration.has_workload_configuration() or len(outputs) != (
        5 if configuration.has_optimizer_configuration() else 2
    ):
        raise RunnerDispatchError.invalid_request
    if configuration.has_optimizer_configuration():
        _admit_training_outputs(outputs)
    var parameter_output = _initial_output(
        outputs,
        "initial_parameters",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    var record_output = _initial_output(
        outputs,
        "initialization_record",
        "kamerton:initialization:1.0",
        "application/json",
    )
    var parameter_bytes: List[UInt8]
    var source: _EngineParameterSource
    var generation: String
    var engine: InitializedEngine
    try:
        engine = initialize(configuration.model_configuration(), initialization)
    except _:
        raise RunnerDispatchError.invalid_result
    try:
        parameter_bytes = dump_parameters(engine).bytes()
    except _:
        raise RunnerDispatchError.invalid_result
    generation = engine.parameter_generation_id()
    source = _EngineParameterSource(engine^)
    var parameter_reference = _initial_reference(
        parameter_output, parameter_bytes
    )
    var payloads = List[RunnerOutputPayload]()
    payloads.append(RunnerOutputPayload(parameter_output, parameter_bytes^))
    if not configuration.has_optimizer_configuration():
        var record = encode_initialization_record(
            configuration.model_configuration(),
            initialization,
            generation,
            parameter_reference,
            Optional[ArtifactReference](),
        )
        payloads.append(RunnerOutputPayload(record_output, record^))
        return _order_initial_outputs(outputs, payloads)
    var training = _prepare_training(
        configuration,
        initialization,
        source,
        generation,
        parameter_reference,
        record_output,
        outputs,
    )
    for index in range(len(training)):
        payloads.append(training[index].copy())
    return _order_initial_outputs(outputs, payloads)


def _order_initial_outputs(
    outputs: List[OutputDeclaration], payloads: List[RunnerOutputPayload]
) raises RunnerDispatchError -> List[RunnerOutputPayload]:
    var ordered = List[RunnerOutputPayload]()
    for declaration in outputs:
        var found = False
        for index in range(len(payloads)):
            if payloads[index].declaration().name() == declaration.name():
                ordered.append(payloads[index].copy())
                found = True
                break
        if not found:
            raise RunnerDispatchError.output_set_mismatch
    return ordered^


def _admit_training_outputs(
    outputs: List[OutputDeclaration],
) raises RunnerDispatchError:
    _ = _initial_output(
        outputs,
        "initial_optimizer_state_tensorpack",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    _ = _initial_output(
        outputs,
        "initial_neuron_reset_ledger",
        "kamerton:optimizer_state:1.0",
        "application/json",
    )
    _ = _initial_output(
        outputs,
        "initial_optimizer_state",
        "kamerton:optimizer_state:1.0",
        "application/json",
    )


def _prepare_training(
    configuration: ConfigurationRecord,
    initialization: AuthenticatedInitializationInput,
    source: _EngineParameterSource,
    generation: String,
    parameter_reference: ArtifactReference,
    record_output: OutputDeclaration,
    outputs: List[OutputDeclaration],
) raises RunnerDispatchError -> List[RunnerOutputPayload]:
    var payloads = List[RunnerOutputPayload]()
    var state_output = _initial_output(
        outputs,
        "initial_optimizer_state_tensorpack",
        "kamerton:tensorpack:1.0",
        "application/vnd.kamerton.tensorpack.v1",
    )
    var ledger_output = _initial_output(
        outputs,
        "initial_neuron_reset_ledger",
        "kamerton:optimizer_state:1.0",
        "application/json",
    )
    var descriptor_output = _initial_output(
        outputs,
        "initial_optimizer_state",
        "kamerton:optimizer_state:1.0",
        "application/json",
    )
    var created = _create_initial_state(configuration, source)
    var state_bytes = _initial_state_bytes(configuration, created)
    var state_reference = _initial_reference(state_output, state_bytes)
    var record = encode_initialization_record(
        configuration.model_configuration(),
        initialization,
        generation,
        parameter_reference,
        Optional[ArtifactReference](state_reference),
    )
    var dumped = _dump_initial_state(configuration, source, created^, record)
    if dumped.state_tensorpack_bytes() != state_bytes:
        raise RunnerDispatchError.invalid_result
    payloads.append(RunnerOutputPayload(state_output, state_bytes^))
    payloads.append(
        RunnerOutputPayload(
            ledger_output, dumped.neuron_reset_generation_ledger_bytes()
        )
    )
    payloads.append(
        RunnerOutputPayload(descriptor_output, dumped.descriptor_bytes())
    )
    payloads.append(RunnerOutputPayload(record_output, record^))
    return payloads^


def _create_initial_state(
    configuration: ConfigurationRecord, source: _EngineParameterSource
) raises RunnerDispatchError -> OptimizerState:
    var optimizer: OptimizerConfiguration
    try:
        optimizer = configuration.optimizer_configuration()
    except _:
        raise RunnerDispatchError.invalid_request
    try:
        return create_state(
            optimizer, configuration.model_configuration(), source
        )
    except _:
        raise RunnerDispatchError.invalid_result


def _initial_state_bytes(
    configuration: ConfigurationRecord, state: OptimizerState
) raises RunnerDispatchError -> List[UInt8]:
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(configuration.model_configuration())
    except _:
        raise RunnerDispatchError.invalid_request
    try:
        return _encode_state_tensorpack(
            plan, _cohort_count(configuration.model_configuration()), state
        )
    except _:
        raise RunnerDispatchError.invalid_result


def _dump_initial_state(
    configuration: ConfigurationRecord,
    source: _EngineParameterSource,
    var created: OptimizerState,
    record: List[UInt8],
) raises RunnerDispatchError -> OptimizerStateArtifactPayloads:
    var model = configuration.model_configuration()
    var optimizer: OptimizerConfiguration
    var execution: ExecutionConfiguration
    var configuration_bytes: List[UInt8]
    try:
        optimizer = configuration.optimizer_configuration()
        execution = configuration.execution_configuration()
        configuration_bytes = serialize_configuration(configuration)
    except _:
        raise RunnerDispatchError.invalid_request
    var root: String
    var configuration_sha256: String
    try:
        root = _sha256_hex(record)
        configuration_sha256 = _sha256_hex(configuration_bytes)
    except _:
        raise RunnerDispatchError.invalid_result
    var ledger = NeuronResetGenerationLedger(
        root, List[NeuronResetGenerationEntry]()
    )
    var state = OptimizerStateAndLedger(created^, ledger^)
    try:
        return dump_state(
            optimizer, model, execution, configuration_sha256, source, state
        )
    except _:
        raise RunnerDispatchError.invalid_result
