"""Device-generic CPU and MAX GPU neuron reset via ModelTrainer."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    LossIdentity,
    WorkloadConfiguration,
)
from kamerton_mojo.configuration.record_versions import RecordConsumedVersions
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.optimizer import OptimizerStateArtifactPayloads
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceResetAuthority,
)
from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.optimizer.reset.reset_admission import _advance_ledger
from kamerton_mojo.optimizer.reset.reset_authority_types import (
    OptimizerResetAuthorityValues,
    OptimizerResetRequest,
)
from kamerton_mojo.optimizer.reset.reset_identity import (
    _parameter_seed_identity,
)
from kamerton_mojo.optimizer.reset.reset_material_admission import (
    _material_request,
)
from kamerton_mojo.optimizer.reset.reset_material_types import (
    OptimizerResetMaterialResult,
)
from kamerton_mojo.optimizer.reset.reset_types import OptimizerResetCoordinate
from kamerton_mojo.optimizer.state_support.state_payload_identity import _hash
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.graph.graph_engine import (
    ExecutionTarget,
    resolve_execution_target,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainer,
    model_trainer_error,
    model_trainer_failure,
)
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
    open_gpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_continuity import (
    capture_optimizer_continuity,
)
from kamerton_mojo.runner.optimizer.optimizer_failure import optimizer_failure
from kamerton_mojo.runner.optimizer.optimizer_parameter_artifacts import (
    checkpoint_output_bytes,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_reset_authority,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.reset.reset_material_provider import (
    NativeResetMaterialProvider,
)
from kamerton_mojo.runner.reset.reset_request import admit_reset_request
from kamerton_mojo.runner.reset.reset_selection import admit_reset_selection
from kamerton_mojo.runner.snapshot.record_version_context import (
    optimizer_reset_prng_semantics_id,
    reset_record_versions,
)
from kamerton_mojo.runner.tensor_artifacts import _payload, _payload_bytes
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
    admit_training_state,
)
from kamerton_mojo.runner.types import EngineRequest, RunnerJsonValue


@fieldwise_init
struct _ExecutedReset(Movable):
    var parameter_bytes: List[UInt8]
    var saved: OptimizerStateArtifactPayloads
    var event_bytes: List[UInt8]
    var source_configuration: String


def _native_reset_request(
    coordinates: List[OptimizerResetCoordinate],
    ledger_payload: List[UInt8],
    initialization: AuthenticatedInitializationInput,
    configuration_sha256: String,
    source_generation: String,
    ledger_sha: String,
    initialization_sha256: String,
    action: String,
) raises OptimizerStateError -> OptimizerResetRequest:
    var versions: RecordConsumedVersions
    var prng_semantics_id: String
    try:
        versions = reset_record_versions()
        prng_semantics_id = optimizer_reset_prng_semantics_id(
            Optional(versions)
        )
    except _:
        raise OptimizerStateError.invalid_reset_authority
    var authorities = OptimizerResetAuthorityValues(
        "kamerton:configuration:1.0",
        configuration_sha256,
        source_generation,
        _parameter_seed_identity(initialization.parameter_seed()),
        ledger_sha,
        initialization_sha256,
        action,
        "",
        prng_semantics_id,
        versions,
    )
    return OptimizerResetRequest(coordinates, ledger_payload, authorities^)


def _run_model_reset[
    Ops: ModelOptimizerOps
](
    mut trainer: ModelTrainer[Ops],
    var configuration: ConfigurationRecord,
    source_update_count: UInt64,
    reset_request: OptimizerResetRequest,
    material: OptimizerResetMaterialResult,
    source_configuration: String,
) raises OperationFailure -> _ExecutedReset:
    var authority: _OptimizerDeviceResetAuthority
    var event_bytes: List[UInt8]
    try:
        authority = _admit_device_reset_authority(
            configuration^,
            trainer.resident_state.continuity.value(),
            source_update_count,
            reset_request,
            material,
        )
        event_bytes = authority.evidence.reset_artifacts().event_payload()
    except error:
        raise optimizer_failure(error)
    try:
        _ = trainer.apply_reset(authority, material)
    except error:
        raise model_trainer_failure(error)
    if (
        trainer.has_forward_cache()
        or trainer.engine.workload_configuration().has_loss_identity()
    ):
        raise OperationFailure(1, False, "reset_unexpected_forward_authority")
    var saved: ModelCheckpointPublication
    try:
        saved = trainer.publish_checkpoint(authority.configuration)
    except error:
        raise model_trainer_error(error)
    var parameter_bytes = saved.parameters.bytes()
    return _ExecutedReset(
        parameter_bytes^,
        saved^.into_optimizer(),
        event_bytes^,
        source_configuration,
    )


def _dispatch_reset_dtype[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var configuration: ConfigurationRecord,
    mut state: AuthenticatedTrainingState,
    initialization: AuthenticatedInitializationInput,
    reset_request: OptimizerResetRequest,
    material: OptimizerResetMaterialResult,
) raises OperationFailure -> _ExecutedReset:
    state.parameters._engine._initialization_input = Optional(initialization)
    var retained = capture_optimizer_continuity(
        request,
        inputs,
        state,
        initialization,
        evidence_refusal="reset_evidence_capture_refused",
        continuity_refusal="reset_continuity_capture_refused",
    )
    var capacity: WorkloadConfiguration
    try:
        capacity = WorkloadConfiguration(1, Optional[LossIdentity]())
    except _:
        raise OperationFailure(1, False, "reset_allocation_capacity_refused")
    if resolved.is_cpu():
        var trainer = open_cpu_trainer[dtype](
            state.parameters,
            capacity,
            configuration,
            state.optimizer,
            retained.continuity,
        )
        return _run_model_reset(
            trainer,
            configuration^,
            state.optimizer.update_count(),
            reset_request,
            material,
            retained.source_configuration,
        )
    comptime if has_accelerator():
        var device = resolved.resolve_gpu_device(request)
        var trainer = open_gpu_trainer[dtype](
            state.parameters,
            capacity,
            configuration,
            state.optimizer,
            retained.continuity,
            device,
        )
        return _run_model_reset(
            trainer,
            configuration^,
            state.optimizer.update_count(),
            reset_request,
            material,
            retained.source_configuration,
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _publish_reset_artifacts(
    request: EngineRequest,
    executed: _ExecutedReset,
    unknown_refusal: String,
) raises OperationFailure -> PreparedGraphArtifacts:
    var outputs = List[RunnerOutputPayload]()
    for declaration in request.expected_outputs():
        var bytes: List[UInt8]
        if declaration.name() == "neuron_reset_event":
            bytes = executed.event_bytes.copy()
        else:
            bytes = checkpoint_output_bytes(
                executed.parameter_bytes,
                executed.saved,
                declaration.name(),
                unknown_refusal,
            )
        outputs.append(RunnerOutputPayload(declaration, bytes^))
    var provenance = List[UInt8]()
    _append_ascii(
        provenance,
        '{"selftest":null,"snapshots":[],"source_state_configuration_sha256":',
    )
    _append_json_string(provenance, executed.source_configuration)
    _append_ascii(provenance, ',"train_steps":[],"update_evidence":null}')
    var value = _json_value(provenance)
    return PreparedGraphArtifacts(outputs^, Optional[RunnerJsonValue](value^))


def _dispatch_reset_compute(
    compute: String,
    resolved: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var configuration: ConfigurationRecord,
    mut state: AuthenticatedTrainingState,
    initialization: AuthenticatedInitializationInput,
    reset_request: OptimizerResetRequest,
    material: OptimizerResetMaterialResult,
) raises OperationFailure -> _ExecutedReset:
    if compute == "bf16":
        return _dispatch_reset_dtype[DType.bfloat16](
            resolved,
            request,
            inputs,
            configuration^,
            state,
            initialization,
            reset_request,
            material,
        )
    if compute == "fp32":
        return _dispatch_reset_dtype[DType.float32](
            resolved,
            request,
            inputs,
            configuration^,
            state,
            initialization,
            reset_request,
            material,
        )
    raise _unimplemented("unsupported_reset_compute_dtype")


def prepare_reset_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Materialize neuron reset and publish five artifacts on CPU or MAX GPU."""
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    var configuration = admit_reset_request(request)
    var state = admit_training_state(request, configuration, inputs)
    var model = configuration.model_configuration()
    var execution: ExecutionConfiguration
    try:
        execution = configuration.execution_configuration()
        _ = configuration.optimizer_configuration()
    except _:
        raise _usage("invalid_reset_configuration")
    var coordinates = admit_reset_selection(
        _payload(inputs, "reset_selection"), model
    )
    var action: String
    try:
        action = _authenticate_request_identity(request).sha256()
    except _:
        raise _usage("invalid_reset_request_identity")
    var initialization = AuthenticatedInitializationInput(
        state.initialization.parameter_seed()
    )
    var ledger_payload = _payload_bytes(inputs, "neuron_reset_ledger")
    var reset_request: OptimizerResetRequest
    var material: OptimizerResetMaterialResult
    try:
        var ledger = state.optimizer.neuron_reset_generation_ledger()
        reset_request = _native_reset_request(
            coordinates,
            ledger_payload,
            initialization,
            state.configuration_sha256,
            state.parameters._engine.parameter_generation_id(),
            _hash(ledger_payload),
            state.initialization.sha256(),
            action,
        )
        var advanced = _advance_ledger(model, ledger, reset_request)
        var material_request = _material_request(
            reset_request, advanced.selections
        )
        var sampler = NativeResetMaterialProvider(
            model,
            initialization.parameter_seed(),
            state.initialization.sha256(),
        )
        material = sampler.materialize_reset_material(material_request)
    except error:
        raise optimizer_failure(error)
    var executed = _dispatch_reset_compute(
        execution.compute_data_type().identifier(),
        resolved,
        request,
        inputs,
        configuration^,
        state,
        initialization,
        reset_request,
        material,
    )
    return _publish_reset_artifacts(request, executed, "unknown_reset_output")
