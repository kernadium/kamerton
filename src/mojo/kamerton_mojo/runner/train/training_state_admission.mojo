"""Authenticate initial training lineage and compatible OPT-STATE-001 resume before numerical work."""

from std.collections import List
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    OptimizerConfiguration,
    ExecutionConfiguration,
)
from kamerton_mojo.configuration.errors import ConfigurationError
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.optimizer import (
    OptimizerStateAndLedger,
    OptimizerStateArtifactPayloads,
    load_state,
)
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _count,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import _capture
from kamerton_mojo.runner.initialization.initialization_lineage import (
    AuthenticatedInitializationRecord,
    decode_initialization_record,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
    _unimplemented,
)
from kamerton_mojo.runner.optimizer.optimizer_failure import (
    optimizer_failure,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    AuthenticatedParameterProducer,
    admit_parameter_producer,
    adopt_parameter_generation,
)
from kamerton_mojo.runner.parameter.parameter_producer_content import (
    reference_at,
    require_mapped_state_identity,
)
from kamerton_mojo.runner.reset.reset_event_admission import (
    admit_reset_event,
    require_direct_reset_material,
    require_reset_lineage,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _authenticate_inputs,
    _validate_generic_request,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.tensor_artifacts import (
    _payload,
    _payload_bytes,
    _payload_reference,
)
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest


@fieldwise_init
struct AuthenticatedTrainingState(Movable):
    var parameters: _EngineParameterSource
    var optimizer: OptimizerStateAndLedger
    var initialization: AuthenticatedInitializationRecord
    var configuration_sha256: String


def configuration_sha256(
    request: EngineRequest,
) raises OperationFailure -> String:
    var bytes = canonical(request.configuration())
    try:
        return _sha256_hex(bytes)
    except _:
        raise _io("training_configuration_digest_failed")


def _require_same_initial_content(
    actual: ArtifactReference, initial: ArtifactReference
) raises OperationFailure:
    # Explicit parameters/initial_parameters and optimizer_state_tensorpack/initial_... role mapping only.
    if (
        actual.contract_id() != initial.contract_id()
        or actual.media_type() != initial.media_type()
        or actual.byte_count() != initial.byte_count()
        or actual.sha256() != initial.sha256()
    ):
        raise _usage(
            "later_training_bytes_require_authenticated_parameter_producer"
        )


def _require_training_request_snapshot(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> Tuple[Bool, Bool]:
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage("invalid_training_state_request")
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io("invalid_training_state_input_snapshot")
    var has_producer = False
    var has_reset = False
    for reference in request.inputs():
        has_producer = (
            has_producer or reference.name() == "parameter_state_report"
        )
        has_reset = has_reset or reference.name() == "last_reset_event"
    return (has_producer, has_reset)


def _require_training_input_formats(
    inputs: List[RunnerInputPayload],
) raises OperationFailure:
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
        "initialization_record",
    ]:
        var reference = _payload_reference(inputs, role)
        var tensor = (
            role == "parameters" or role == "optimizer_state_tensorpack"
        )
        var contract = "kamerton:tensorpack:1.0" if tensor else (
            "kamerton:initialization:1.0" if role
            == "initialization_record" else "kamerton:optimizer_state:1.0"
        )
        if reference.contract_id() != contract or reference.media_type() != (
            "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
        ):
            raise _usage("training_state_input_contract_or_media_mismatch")


def _admit_training_initialization(
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> AuthenticatedInitializationRecord:
    var record_payload = _payload(inputs, "initialization_record")
    var record_reference = record_payload.reference()
    var record_count = _count(record_reference)
    var initialization: AuthenticatedInitializationRecord
    try:
        initialization = decode_initialization_record(
            record_payload.bytes(),
            record_count,
            record_reference.sha256(),
            configuration.model_configuration(),
        )
    except error:
        if error == ConfigurationError.semantic:
            raise _usage("training_initialization_model_or_lineage_mismatch")
        raise _io("invalid_training_initialization_record")
    return initialization^


def _training_parameter_authority(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    mut engine: InitializedEngine,
    parameter_payload: RunnerInputPayload,
    initialization: AuthenticatedInitializationRecord,
    initial_tensorpack: Optional[ArtifactReference],
    has_producer: Bool,
    authenticated_gradient_generation: Optional[String],
) raises OperationFailure -> Optional[AuthenticatedParameterProducer]:
    var producer = Optional[AuthenticatedParameterProducer]()
    if authenticated_gradient_generation:
        if has_producer or request.verb() != "apply-optimizer":
            raise _usage(
                "gradient_parameter_authority_requires_only_apply_optimizer"
            )
        adopt_parameter_generation(
            engine, parameter_payload, authenticated_gradient_generation.value()
        )
    elif has_producer:
        var admitted = admit_parameter_producer(inputs)
        for role in [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
        ]:
            require_mapped_state_identity(
                _payload_reference(inputs, role),
                reference_at(admitted.report.outputs, "next_" + role),
            )
        adopt_parameter_generation(
            engine, parameter_payload, admitted.generation
        )
        if admitted.report.verb == "reset-neurons":
            var event = admit_reset_event(_payload(inputs, "last_reset_event"))
            require_direct_reset_material(
                configuration.model_configuration(), event, engine
            )
        producer = Optional[AuthenticatedParameterProducer](admitted^)
    else:
        _require_same_initial_content(
            parameter_payload.reference(), initialization.parameter_tensorpack()
        )
        _require_same_initial_content(
            _payload_reference(inputs, "optimizer_state_tensorpack"),
            initial_tensorpack.value(),
        )
        if (
            engine.parameter_generation_id()
            != initialization.parameter_generation_id()
            or engine.parameter_fingerprint_sha256()
            != initialization.parameter_generation_id()
        ):
            raise _usage(
                "initial_parameter_generation_and_fingerprint_mismatch"
            )
    return producer^


struct _TrainingOptimizerAdmission(Movable):
    var state: Optional[OptimizerStateAndLedger]
    var target_sha: String

    def __init__(
        out self, var state: OptimizerStateAndLedger, target_sha: String
    ):
        self.state = state^
        self.target_sha = target_sha


def _load_training_optimizer_state(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    source: _EngineParameterSource,
    optimizer_configuration: OptimizerConfiguration,
    execution: ExecutionConfiguration,
) raises OperationFailure -> _TrainingOptimizerAdmission:
    var descriptor = _payload(inputs, "optimizer_state")
    var descriptor_reference = descriptor.reference()
    var descriptor_count = _count(descriptor_reference)
    var target_sha = configuration_sha256(request)
    var state: OptimizerStateAndLedger
    var tensorpack_bytes = _payload_bytes(inputs, "optimizer_state_tensorpack")
    var ledger_bytes = _payload_bytes(inputs, "neuron_reset_ledger")
    try:
        var payloads = OptimizerStateArtifactPayloads(
            descriptor.bytes(), tensorpack_bytes, ledger_bytes
        )
        state = load_state(
            optimizer_configuration,
            configuration.model_configuration(),
            execution,
            target_sha,
            source,
            payloads,
            descriptor_count,
            descriptor_reference.sha256(),
        )
    except error:
        raise optimizer_failure(error)
    return _TrainingOptimizerAdmission(state^, target_sha)


def _require_training_reset_lineage(
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    initialization: AuthenticatedInitializationRecord,
    state: OptimizerStateAndLedger,
    has_reset: Bool,
) raises OperationFailure:
    try:
        initialization.require_training_lineage(
            state.initialization_event_identity_sha256()
        )
    except _:
        raise _usage("training_initialization_and_ledger_root_mismatch")
    if has_reset:
        var event = admit_reset_event(_payload(inputs, "last_reset_event"))
        require_reset_lineage(
            configuration.model_configuration(),
            state,
            initialization.parameter_seed(),
            initialization.sha256(),
            _payload_reference(inputs, "neuron_reset_ledger").sha256(),
            event,
        )
    elif state.ledger_entry_count() != 0:
        raise _usage(
            "saved_reset_generations_require_retained_last_reset_event"
        )


def _require_training_producer_identity(
    state: OptimizerStateAndLedger,
    producer: Optional[AuthenticatedParameterProducer],
    authenticated_gradient_generation: Optional[String],
    has_reset: Bool,
) raises OperationFailure:
    if producer:
        var count = producer.value().update_count
        if (
            state.parameter_generation_id() != producer.value().generation
            or count
            and state.update_count() != count.value()
        ):
            raise _usage(
                "current_optimizer_state_differs_from_producer_after_identity"
            )
    elif not authenticated_gradient_generation and state.update_count() != 0:
        raise _usage(
            "later_training_state_requires_authenticated_parameter_producer"
        )
    if (
        not producer
        and not authenticated_gradient_generation
        and (has_reset or state.ledger_entry_count() != 0)
    ):
        raise _usage(
            "reset_training_state_requires_authenticated_parameter_producer"
        )


def admit_training_state(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    authenticated_gradient_generation: Optional[String] = Optional[String](),
) raises OperationFailure -> AuthenticatedTrainingState:
    """Current initial/produced-state boundary; no fingerprint or seed fallback for later authority."""
    var roles = _require_training_request_snapshot(request, inputs)
    var optimizer_configuration: OptimizerConfiguration
    var execution: ExecutionConfiguration
    try:
        optimizer_configuration = configuration.optimizer_configuration()
        execution = configuration.execution_configuration()
    except _:
        raise _usage("training_state_requires_optimizer_and_execution")
    _require_training_input_formats(inputs)
    var initialization = _admit_training_initialization(configuration, inputs)
    var initial_tensorpack = initialization.initial_state_tensorpack()
    if not initial_tensorpack:
        raise _usage("graph_only_initialization_has_no_training_state")
    var parameter_payload = _payload(inputs, "parameters")
    var engine = _capture(
        configuration.model_configuration(), parameter_payload
    )
    var producer = _training_parameter_authority(
        request,
        configuration,
        inputs,
        engine,
        parameter_payload,
        initialization,
        initial_tensorpack,
        roles[0],
        authenticated_gradient_generation,
    )
    var source = _EngineParameterSource(engine^)
    var admitted = _load_training_optimizer_state(
        request,
        configuration,
        inputs,
        source,
        optimizer_configuration,
        execution,
    )
    _require_training_reset_lineage(
        configuration, inputs, initialization, admitted.state.value(), roles[1]
    )
    _require_training_producer_identity(
        admitted.state.value(),
        producer,
        authenticated_gradient_generation,
        roles[1],
    )
    return AuthenticatedTrainingState(
        source^, admitted.state.take(), initialization^, admitted.target_sha
    )
