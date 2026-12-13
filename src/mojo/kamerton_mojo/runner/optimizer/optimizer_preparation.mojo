"""Device-generic CPU and MAX GPU optimizer application via ModelTrainer."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.optimizer import (
    OptimizerFreezeSelection,
    OptimizerStateArtifactPayloads,
)
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
    hash_update_step_operands,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    hash_configuration_record,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.freeze_selection import admit_freeze_selection
from kamerton_mojo.runner.gradient_snapshot_admission import (
    AuthenticatedOptimizerGradients,
    admit_optimizer_gradients,
)
from kamerton_mojo.runner.graph.graph_engine import (
    ExecutionTarget,
    resolve_execution_target,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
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
from kamerton_mojo.runner.optimizer.optimizer_request import (
    admit_optimizer_request,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.train.training_evidence import (
    training_state_input_members,
)
from kamerton_mojo.runner.train.training_phase_identity import (
    _phase_content_identity,
    derive_update_generation,
)
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
    admit_training_state,
)
from kamerton_mojo.runner.train.training_step_preparation import (
    assemble_training_checkpoint_artifacts,
)
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.tensorpack import TensorRecord


@fieldwise_init
struct _AppliedOptimizerCheckpoint(Movable):
    var parameter_bytes: List[UInt8]
    var saved: OptimizerStateArtifactPayloads
    var source_configuration: String
    var next_count: UInt64


def _capture_optimizer_authority(
    request: EngineRequest,
    state: AuthenticatedTrainingState,
    initialization: AuthenticatedInitializationInput,
    imported: AuthenticatedOptimizerGradients,
    freeze: RunnerInputPayload,
    var selection: OptimizerFreezeSelection,
) raises OperationFailure -> _OptimizerDeviceUpdateAuthority:
    var input_identity = _phase_content_identity(imported.input, "input")
    var target_identity = _phase_content_identity(imported.target, "target")
    var freeze_identity = _phase_content_identity(
        freeze.reference(), "freeze_selection"
    )
    var authority_configuration: ConfigurationRecord
    try:
        authority_configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_apply_optimizer_configuration")
    var configuration_sha = hash_configuration_record(authority_configuration)
    try:
        var operand_sha = hash_update_step_operands(
            input_bits=List[UInt32](), target_bits=List[UInt32]()
        )
        return _OptimizerDeviceUpdateAuthority(
            configuration=authority_configuration^,
            configuration_sha256=configuration_sha,
            source_generation=state.optimizer.parameter_generation_id(),
            source_update_count=state.optimizer.update_count(),
            initialization_sha256=state.initialization.sha256(),
            parameter_seed=initialization.parameter_seed(),
            input_identity=input_identity^,
            target_identity=target_identity^,
            freeze_identity=freeze_identity^,
            operand_sha256=operand_sha,
            target_bits=List[UInt32](),
            input_f32=List[Float32](),
            target_f32=List[Float32](),
            freeze_selection=selection^,
        )
    except error:
        raise optimizer_failure(error)


def _run_model_optimizer_step[
    Ops: ModelOptimizerOps
](
    mut trainer: ModelTrainer[Ops],
    configuration: ConfigurationRecord,
    authority: _OptimizerDeviceUpdateAuthority,
    records: List[TensorRecord],
    gradient_sha256: String,
    next_generation: String,
    source_count: UInt64,
    source_configuration: String,
) raises OperationFailure -> _AppliedOptimizerCheckpoint:
    var after_gen: String
    try:
        var _, updated_gen = trainer.apply_supplied_gradients(
            authority, records, gradient_sha256
        )
        after_gen = updated_gen
    except error:
        raise model_trainer_failure(error)
    if trainer.has_forward_cache() or after_gen != next_generation:
        raise OperationFailure(1, False, "optimizer_update_identity_mismatch")
    var saved: ModelCheckpointPublication
    try:
        saved = trainer.publish_checkpoint(configuration)
    except error:
        raise model_trainer_error(error)
    if source_count == UInt64.MAX or saved.update_count != source_count + 1:
        raise OperationFailure(1, False, "optimizer_terminal_count_mismatch")
    var parameter_bytes = saved.parameters.bytes()
    var next_count = saved.update_count
    return _AppliedOptimizerCheckpoint(
        parameter_bytes^,
        saved^.into_optimizer(),
        source_configuration,
        next_count,
    )


def _dispatch_optimizer_dtype[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    state: AuthenticatedTrainingState,
    authority: _OptimizerDeviceUpdateAuthority,
    records: List[TensorRecord],
    gradient_sha256: String,
    next_generation: String,
    source_count: UInt64,
    inputs: List[RunnerInputPayload],
    initialization: AuthenticatedInitializationInput,
) raises OperationFailure -> _AppliedOptimizerCheckpoint:
    var retained = capture_optimizer_continuity(
        request,
        inputs,
        state,
        initialization,
        evidence_refusal="optimizer_reset_evidence_capture_refused",
        continuity_refusal="optimizer_continuity_capture_refused",
    )
    if resolved.is_cpu():
        var trainer = open_cpu_trainer[dtype](
            state.parameters,
            workload,
            configuration,
            state.optimizer,
            retained.continuity,
        )
        return _run_model_optimizer_step(
            trainer,
            configuration,
            authority,
            records,
            gradient_sha256,
            next_generation,
            source_count,
            retained.source_configuration,
        )
    comptime if has_accelerator():
        var device = resolved.resolve_gpu_device(request)
        var trainer = open_gpu_trainer[dtype](
            state.parameters,
            workload,
            configuration,
            state.optimizer,
            retained.continuity,
            device,
        )
        return _run_model_optimizer_step(
            trainer,
            configuration,
            authority,
            records,
            gradient_sha256,
            next_generation,
            source_count,
            retained.source_configuration,
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _dispatch_optimizer_compute(
    compute: String,
    resolved: ExecutionTarget,
    request: EngineRequest,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    state: AuthenticatedTrainingState,
    imported: AuthenticatedOptimizerGradients,
    freeze_payload: RunnerInputPayload,
    var freeze: OptimizerFreezeSelection,
    next_generation: String,
    source_count: UInt64,
    inputs: List[RunnerInputPayload],
    initialization: AuthenticatedInitializationInput,
) raises OperationFailure -> _AppliedOptimizerCheckpoint:
    var authority = _capture_optimizer_authority(
        request, state, initialization, imported, freeze_payload, freeze^
    )
    if compute == "bf16":
        return _dispatch_optimizer_dtype[DType.bfloat16](
            resolved,
            request,
            configuration,
            workload,
            state,
            authority,
            imported.records,
            imported.gradient_sha256,
            next_generation,
            source_count,
            inputs,
            initialization,
        )
    if compute == "fp32":
        return _dispatch_optimizer_dtype[DType.float32](
            resolved,
            request,
            configuration,
            workload,
            state,
            authority,
            imported.records,
            imported.gradient_sha256,
            next_generation,
            source_count,
            inputs,
            initialization,
        )
    raise _unimplemented("unsupported_optimizer_compute_dtype")


def prepare_optimizer_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Apply authenticated gradients on CPU or MAX GPU and publish checkpoint."""
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    var configuration = admit_optimizer_request(request)
    var imported = admit_optimizer_gradients(
        request, configuration, inputs, producer, decisions
    )
    var state = admit_training_state(
        request, configuration, inputs, Optional(imported.generation)
    )
    var model = configuration.model_configuration()
    var execution: ExecutionConfiguration
    var workload: WorkloadConfiguration
    try:
        execution = configuration.execution_configuration()
        workload = configuration.workload_configuration()
        _ = configuration.optimizer_configuration()
    except _:
        raise _usage("invalid_apply_optimizer_configuration")
    var freeze_payload = _payload(inputs, "freeze_selection")
    var freeze = admit_freeze_selection(freeze_payload, model)
    var initialization = AuthenticatedInitializationInput(
        state.initialization.parameter_seed()
    )
    state.parameters._engine._initialization_input = Optional(initialization)
    var members = training_state_input_members(inputs)
    var source_generation = state.parameters._engine.parameter_generation_id()
    var source_count = state.optimizer.update_count()
    var lineage = state.optimizer.initialization_event_identity_sha256()
    var next_generation = derive_update_generation(
        state.configuration_sha256,
        source_generation,
        source_count,
        imported.input,
        imported.target,
        freeze_payload.reference(),
        lineage,
    )
    var applied = _dispatch_optimizer_compute(
        execution.compute_data_type().identifier(),
        resolved,
        request,
        configuration,
        workload,
        state,
        imported,
        freeze_payload,
        freeze^,
        next_generation,
        source_count,
        inputs,
        initialization,
    )
    return assemble_training_checkpoint_artifacts(
        request,
        applied.parameter_bytes,
        applied.saved,
        "unknown_apply_optimizer_output",
        applied.source_configuration,
        members,
        source_generation,
        next_generation,
        source_count,
        applied.next_count,
        freeze_payload.reference(),
    )
