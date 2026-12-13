"""Device-generic CPU and MAX GPU train-step preparation via ModelTrainer."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.optimizer import OptimizerStateArtifactPayloads
from kamerton_mojo.optimizer.device.device_update_authority import (
    _OptimizerDeviceUpdateAuthority,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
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
from kamerton_mojo.runner.graph.graph_snapshot import encode_graph_snapshot
from kamerton_mojo.runner.graph.model_graph_execution import (
    encode_model_backward_packs,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTerminalTrainStep,
    ModelTrainer,
    model_trainer_error,
    model_trainer_failure,
)
from kamerton_mojo.runner.optimizer.model_trainer_factory import (
    open_cpu_trainer,
    open_gpu_trainer,
)
from kamerton_mojo.runner.optimizer.optimizer_continuity import (
    _OptimizerContinuity,
    capture_optimizer_continuity,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_artifacts import (
    checkpoint_output_bytes,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_transaction import (
    _admit_device_update_authority,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _encode_max_forward_view,
    _payload,
    _payload_reference,
)
from kamerton_mojo.runner.train.training_evidence import (
    training_provenance,
    training_state_input_members,
)
from kamerton_mojo.runner.train.training_phase_identity import (
    derive_update_generation,
)
from kamerton_mojo.runner.train.training_request import admit_training_step
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
    admit_training_state,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import ResourceBudget, hash_tensor_pack


def _reference(
    output: RunnerOutputPayload,
) raises OperationFailure -> ArtifactReference:
    var bytes = output.bytes()
    var sha: String
    try:
        sha = hash_tensor_pack(bytes)
    except _:
        raise _io("training_output_digest_failed")
    var declaration = output.declaration()
    return ArtifactReference(
        declaration.name(),
        declaration.contract_id(),
        declaration.media_type(),
        declaration.path(),
        String(len(bytes)),
        sha,
    )


@fieldwise_init
struct _ExecutedTrainingStep(Movable):
    var output_bytes: List[UInt8]
    var backward_bytes: List[UInt8]
    var gradient_bytes: List[UInt8]
    var gradient_count: UInt64
    var parameter_bytes: List[UInt8]
    var saved: OptimizerStateArtifactPayloads
    var source_configuration: String
    var source_generation: String
    var next_generation: String
    var source_count: UInt64
    var next_count: UInt64


def _encode_training_step(
    state: AuthenticatedTrainingState,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute: String,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
    freeze_payload: RunnerInputPayload,
    source_configuration: String,
    source_generation: String,
    source_count: UInt64,
    var terminal: ModelTerminalTrainStep,
    var saved: ModelCheckpointPublication,
) raises OperationFailure -> _ExecutedTrainingStep:
    if source_count == UInt64.MAX or saved.update_count != source_count + 1:
        raise OperationFailure(1, False, "training_terminal_count_mismatch")
    var packed = encode_model_backward_packs(
        terminal.backward,
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
    )
    var next_generation = derive_update_generation(
        state.configuration_sha256,
        source_generation,
        source_count,
        input_payload.reference(),
        target_payload.reference(),
        freeze_payload.reference(),
        state.initialization.sha256(),
    )
    if next_generation != terminal.after_generation:
        raise _io("training_observed_gradient_generation_mismatch")
    var output_bytes = _encode_max_forward_view(
        "output",
        terminal.output_bits.copy(),
        [UInt64(workload.batch_size()), UInt64(model.output_width())],
        compute,
    )
    var parameter_bytes = saved.parameters.bytes()
    var next_count = saved.update_count
    var grad_count = packed.gradient_count
    return _ExecutedTrainingStep(
        output_bytes^,
        packed.output_bytes.copy(),
        packed.gradient_bytes.copy(),
        grad_count,
        parameter_bytes^,
        saved^.into_optimizer(),
        source_configuration,
        source_generation,
        next_generation,
        source_count,
        next_count,
    )


def _run_model_training_step[
    Ops: ModelOptimizerOps
](
    mut trainer: ModelTrainer[Ops],
    request: EngineRequest,
    state: AuthenticatedTrainingState,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    publication_config: ConfigurationRecord,
    authority: _OptimizerDeviceUpdateAuthority,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
    freeze_payload: RunnerInputPayload,
    source_configuration: String,
    source_generation: String,
    source_count: UInt64,
    compute: String,
) raises OperationFailure -> _ExecutedTrainingStep:
    var terminal: ModelTerminalTrainStep
    try:
        terminal = trainer.execute_train_step_with_artifacts(
            authority, request.request_id()
        )
    except error:
        raise model_trainer_failure(error)
    if (
        terminal.backward.parameter_generation_id != source_generation
        or terminal.before_generation != source_generation
        or terminal.backward.batch_identity != request.request_id()
        or trainer.has_forward_cache()
    ):
        raise OperationFailure(
            1, False, "training_actual_phase_identity_mismatch"
        )
    var saved: ModelCheckpointPublication
    try:
        saved = trainer.publish_checkpoint(publication_config)
    except error:
        raise model_trainer_error(error)
    return _encode_training_step(
        state,
        model,
        workload,
        compute,
        input_payload,
        target_payload,
        freeze_payload,
        source_configuration,
        source_generation,
        source_count,
        terminal^,
        saved^,
    )


@fieldwise_init
struct _AdmittedTrainingStepPhase(Movable):
    var publication_config: ConfigurationRecord
    var authority: _OptimizerDeviceUpdateAuthority
    var freeze_payload: RunnerInputPayload
    var source_generation: String
    var source_count: UInt64
    var retained: _OptimizerContinuity


def _admit_training_step_phase(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    mut state: AuthenticatedTrainingState,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
) raises OperationFailure -> _AdmittedTrainingStepPhase:
    var initialization = AuthenticatedInitializationInput(
        state.initialization.parameter_seed()
    )
    state.parameters._engine._initialization_input = Optional(initialization)
    var retained = capture_optimizer_continuity(
        request,
        inputs,
        state,
        initialization,
        evidence_refusal="training_reset_evidence_capture_refused",
        continuity_refusal="training_continuity_capture_refused",
    )
    var source_generation = state.optimizer.parameter_generation_id()
    var source_count = state.optimizer.update_count()
    var freeze_payload = _payload(inputs, "freeze_selection")
    var authority_config: ConfigurationRecord
    var publication_config: ConfigurationRecord
    try:
        authority_config = _admit_configuration(request)
        publication_config = _admit_configuration(request)
    except _:
        raise _usage("invalid_training_configuration")
    var authority = _admit_device_update_authority(
        authority_config^,
        source_generation,
        source_count,
        state.initialization.sha256(),
        initialization,
        input_payload,
        target_payload,
        freeze_payload,
    )
    return _AdmittedTrainingStepPhase(
        publication_config^,
        authority^,
        freeze_payload^,
        source_generation,
        source_count,
        retained^,
    )


def _dispatch_training_step_dtype[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    mut state: AuthenticatedTrainingState,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    compute: String,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
) raises OperationFailure -> _ExecutedTrainingStep:
    var phase = _admit_training_step_phase(
        request, inputs, state, input_payload, target_payload
    )
    if resolved.is_cpu():
        var trainer = open_cpu_trainer[dtype](
            state.parameters,
            workload,
            phase.publication_config,
            state.optimizer,
            phase.retained.continuity,
        )
        return _run_model_training_step(
            trainer,
            request,
            state,
            model,
            workload,
            phase.publication_config,
            phase.authority,
            input_payload,
            target_payload,
            phase.freeze_payload,
            phase.retained.source_configuration,
            phase.source_generation,
            phase.source_count,
            compute,
        )
    comptime if has_accelerator():
        var device = resolved.resolve_gpu_device(request)
        var trainer = open_gpu_trainer[dtype](
            state.parameters,
            workload,
            phase.publication_config,
            state.optimizer,
            phase.retained.continuity,
            device,
        )
        return _run_model_training_step(
            trainer,
            request,
            state,
            model,
            workload,
            phase.publication_config,
            phase.authority,
            input_payload,
            target_payload,
            phase.freeze_payload,
            phase.retained.source_configuration,
            phase.source_generation,
            phase.source_count,
            compute,
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _training_outputs(
    request: EngineRequest,
    executed: _ExecutedTrainingStep,
    unknown_refusal: String,
) raises OperationFailure -> List[RunnerOutputPayload]:
    var outputs = List[RunnerOutputPayload]()
    for declaration in request.expected_outputs():
        var bytes: List[UInt8]
        if declaration.name() == "output":
            bytes = executed.output_bytes.copy()
        elif declaration.name() == "backward_output":
            bytes = executed.backward_bytes.copy()
        elif declaration.name() == "gradient_snapshot":
            bytes = executed.gradient_bytes.copy()
        else:
            bytes = checkpoint_output_bytes(
                executed.parameter_bytes,
                executed.saved,
                declaration.name(),
                unknown_refusal,
            )
        outputs.append(RunnerOutputPayload(declaration, bytes^))
    return outputs^


def _publish_training_step_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    state: AuthenticatedTrainingState,
    input_payload: RunnerInputPayload,
    target_payload: RunnerInputPayload,
    executed: _ExecutedTrainingStep,
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> PreparedGraphArtifacts:
    var outputs = _training_outputs(
        request, executed, "unknown_training_output"
    )
    var references = List[ArtifactReference]()
    var gradient_reference = Optional[ArtifactReference]()
    for index in range(len(outputs)):
        var reference = _reference(outputs[index])
        if reference.name() == "gradient_snapshot":
            gradient_reference = Optional(reference)
        references.append(reference)
    if not gradient_reference:
        raise _usage("missing_training_gradient_output")
    var snapshot = encode_graph_snapshot(
        request,
        state.parameters._engine,
        False,
        input_payload.reference(),
        Optional(target_payload.reference()),
        gradient_reference.value(),
        executed.gradient_bytes,
        ResourceBudget(
            UInt64(len(executed.gradient_bytes)),
            UInt32(executed.gradient_count),
            UInt64(len(executed.gradient_bytes)),
        ),
        producer,
        decisions,
    )
    var provenance = training_provenance(
        Optional(snapshot^),
        executed.source_configuration,
        training_state_input_members(inputs),
        references,
        executed.source_generation,
        executed.next_generation,
        executed.source_count,
        executed.next_count,
        _payload_reference(inputs, "freeze_selection"),
    )
    return PreparedGraphArtifacts(
        outputs^, Optional[RunnerJsonValue](provenance^)
    )


def prepare_training_step_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Execute one CPU or MAX GPU train-step and publish artifacts."""
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    var admission = admit_training_step(request)
    if admission.has_diagnostic:
        raise _unimplemented("training_diagnostic_adapter_not_implemented")
    var state = admit_training_state(request, admission.configuration, inputs)
    var model = admission.configuration.model_configuration()
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    try:
        workload = admission.configuration.workload_configuration()
        execution = admission.configuration.execution_configuration()
        _ = admission.configuration.optimizer_configuration()
    except _:
        raise _usage("invalid_training_configuration")
    var input_payload = _payload(inputs, "input")
    var target_payload = _payload(inputs, "target")
    var compute = execution.compute_data_type().identifier()
    var executed: _ExecutedTrainingStep
    if compute == "bf16":
        executed = _dispatch_training_step_dtype[DType.bfloat16](
            resolved,
            request,
            inputs,
            state,
            model,
            workload,
            compute,
            input_payload,
            target_payload,
        )
    elif compute == "fp32":
        executed = _dispatch_training_step_dtype[DType.float32](
            resolved,
            request,
            inputs,
            state,
            model,
            workload,
            compute,
            input_payload,
            target_payload,
        )
    else:
        raise _unimplemented("unsupported_training_compute_dtype")
    return _publish_training_step_artifacts(
        request,
        inputs,
        state,
        input_payload,
        target_payload,
        executed,
        producer,
        decisions,
    )


def assemble_training_checkpoint_artifacts(
    request: EngineRequest,
    parameter_bytes: List[UInt8],
    saved: OptimizerStateArtifactPayloads,
    unknown_output_refusal: String,
    source_configuration: String,
    before_members: List[ArtifactReference],
    source_generation: String,
    next_generation: String,
    source_count: UInt64,
    next_count: UInt64,
    freeze_reference: ArtifactReference,
    steps: Optional[RunnerJsonValue] = Optional[RunnerJsonValue](),
) raises OperationFailure -> PreparedGraphArtifacts:
    """Assemble four checkpoint outputs and their training provenance envelope."""
    var outputs = List[RunnerOutputPayload]()
    var references = List[ArtifactReference]()
    for declaration in request.expected_outputs():
        var bytes = checkpoint_output_bytes(
            parameter_bytes,
            saved,
            declaration.name(),
            unknown_output_refusal,
        )
        var output = RunnerOutputPayload(declaration, bytes^)
        references.append(_reference(output))
        outputs.append(output^)
    var provenance = training_provenance(
        Optional[RunnerJsonValue](),
        source_configuration,
        before_members,
        references,
        source_generation,
        next_generation,
        source_count,
        next_count,
        freeze_reference,
        steps,
    )
    return PreparedGraphArtifacts(
        outputs^, Optional[RunnerJsonValue](provenance^)
    )
