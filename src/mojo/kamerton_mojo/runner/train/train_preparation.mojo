"""Device-generic CPU and MAX GPU multi-step train runner via ModelTrainer."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import (
    AuthenticatedInitializationInput,
    ExecutionConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.engine.model_forward_port import ForwardOutputCapture
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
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
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_checkpoint import (
    ModelCheckpointPublication,
)
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainStepResult,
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
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.train.train_progress import (
    TrainProgress,
    encode_single_step_records,
    step_record_from_loss_bits,
)
from kamerton_mojo.runner.train.train_request import (
    TrainAdmission,
    admit_train,
    ordinal_text,
)
from kamerton_mojo.runner.train.train_sequence_control import (
    _PreparedTrainContext,
    prepare_train_step_context,
    rebind_train_pair_authority,
)
from kamerton_mojo.runner.train.training_evidence import (
    training_state_input_members,
)
from kamerton_mojo.runner.train.training_state_admission import (
    AuthenticatedTrainingState,
    admit_training_state,
)
from kamerton_mojo.runner.train.training_step_preparation import (
    assemble_training_checkpoint_artifacts,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
)


struct _AdmittedTrainSetup(Movable):
    var admission: Optional[TrainAdmission]
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    var state: AuthenticatedTrainingState
    var continuity: _OptimizerDeviceContinuity
    var source_configuration: String
    var source_generation: String
    var source_count: UInt64
    var step_context: Optional[_PreparedTrainContext]

    def __init__(
        out self,
        var admission: TrainAdmission,
        workload: WorkloadConfiguration,
        var execution: ExecutionConfiguration,
        var state: AuthenticatedTrainingState,
        var continuity: _OptimizerDeviceContinuity,
        source_configuration: String,
        source_generation: String,
        source_count: UInt64,
        var step_context: _PreparedTrainContext,
    ):
        self.admission = Optional(admission^)
        self.workload = workload
        self.execution = execution^
        self.state = state^
        self.continuity = continuity^
        self.source_configuration = source_configuration
        self.source_generation = source_generation
        self.source_count = source_count
        self.step_context = Optional(step_context^)


def _admit_train_setup(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var admission: TrainAdmission,
) raises OperationFailure -> _AdmittedTrainSetup:
    var state = admit_training_state(request, admission.configuration, inputs)
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    try:
        workload = admission.configuration.workload_configuration()
        execution = admission.configuration.execution_configuration()
        _ = admission.configuration.optimizer_configuration()
    except _:
        raise _usage("invalid_train_configuration")
    var initialization = AuthenticatedInitializationInput(
        state.initialization.parameter_seed()
    )
    state.parameters._engine._initialization_input = Optional(initialization)
    var retained = capture_optimizer_continuity(
        request,
        inputs,
        state,
        initialization,
        evidence_refusal="train_reset_evidence_capture_refused",
        continuity_refusal="train_continuity_capture_refused",
    )
    var source_cfg = retained.source_configuration
    var source_gen = state.parameters._engine.parameter_generation_id()
    var source_count = state.optimizer.update_count()
    if UInt64.MAX - source_count < UInt64(admission.step_count):
        raise _usage("train_update_count_would_overflow_uint64")
    var freeze_payload = _payload(inputs, "freeze_selection")
    var step_context = prepare_train_step_context(
        configuration=admission.configuration,
        workload=workload,
        inputs=inputs,
        pair_count=admission.pair_count,
        freeze_payload=freeze_payload,
        source_generation=source_gen,
        source_update_count=source_count,
        initialization_sha256=state.initialization.sha256(),
        initialization=initialization,
    )
    return _AdmittedTrainSetup(
        admission^,
        workload,
        execution^,
        state^,
        retained^.into_continuity(),
        source_cfg,
        source_gen,
        source_count,
        step_context^,
    )


struct PreparedModelTrain[Ops: ModelOptimizerOps](Movable):
    """Single resident multi-step train owner shared by CPU and MAX GPU."""

    var _trainer: ModelTrainer[Self.Ops]
    var _pair_count: Int
    var _context: _PreparedTrainContext
    var _source_configuration: String
    var _source_generation: String
    var _source_count: UInt64
    var _count: UInt64
    var _before_members: List[ArtifactReference]
    var _progress: TrainProgress

    def __init__(
        out self,
        var trainer: ModelTrainer[Self.Ops],
        var setup: _AdmittedTrainSetup,
        inputs: List[RunnerInputPayload],
    ) raises OperationFailure:
        var before_members = training_state_input_members(inputs)
        var admission = setup.admission.take()
        self._trainer = trainer^
        self._pair_count = admission.pair_count
        self._context = setup.step_context.take()
        self._source_configuration = setup.source_configuration
        self._source_generation = setup.source_generation
        self._source_count = setup.source_count
        self._count = setup.source_count
        self._before_members = before_members^
        self._progress = TrainProgress(admission.step_count, admission.mode)

    def work_limit(self) -> Int:
        return self._progress.limit

    def _execute_step(
        mut self, request: EngineRequest, ordinal: Int
    ) raises OperationFailure:
        var pair_index: Int
        var batch_id: String
        var capture: ForwardOutputCapture
        if self._progress.is_cyclic():
            pair_index = ordinal % self._pair_count
            batch_id = "train_sequence_" + ordinal_text(ordinal)
            capture = ForwardOutputCapture.omit_all()
        else:
            pair_index = ordinal
            batch_id = (
                request.request_id()
                + ":"
                + self._context.pairs[pair_index].ordinal_spelling
            )
            capture = ForwardOutputCapture.omit()
        var before = self._trainer.parameter_generation_id()
        rebind_train_pair_authority(
            self._context.pairs[pair_index],
            source_generation=before,
            source_update_count=self._count,
        )
        var receipt: ModelTrainStepResult
        try:
            receipt = self._trainer.execute_resident_train_step(
                self._context.pairs[pair_index].authority,
                self._context.pairs[pair_index].loss_input,
                batch_id,
                capture,
            )
        except error:
            raise model_trainer_failure(error)
        if (
            receipt.before_generation != before
            or receipt.after_generation
            != self._trainer.parameter_generation_id()
        ):
            raise OperationFailure(1, False, "train_update_receipt_mismatch")
        self._count += 1
        if self._progress.is_cyclic():
            self._progress.record_cyclic_step(
                pair_index=pair_index,
                before_generation=receipt.before_generation,
                after_generation=receipt.after_generation,
            )
        else:
            ref pair = self._context.pairs[pair_index]
            self._progress.record_contiguous_step(
                ordinal=ordinal,
                ordinal_spelling=pair.ordinal_spelling,
                input_ref=pair.input_ref,
                target_ref=pair.target_ref,
                before_generation=receipt.before_generation,
                after_generation=receipt.after_generation,
                loss_bits=receipt.loss_bits,
            )

    def run(
        mut self, request: EngineRequest, count: Int
    ) raises OperationFailure -> UInt64:
        """Run count steps; each step synchronizes device work before returning."""
        # ModelTrainer._commit_update synchronizes the device stream both in
        # ops.apply_update (device status readback) and engine.adopt_updated_masters
        # (_check_backend_status -> read_status), so no device work remains in
        # flight when run() returns to emit COMPLETED.
        var start = self._progress.reserve(count)
        for ordinal in range(start, start + count):
            self._execute_step(request, ordinal)
        if self._count - self._source_count != UInt64(start + count):
            raise OperationFailure(
                1, False, "train_prefix_actual_update_count_differs"
            )
        return self._progress.complete(count)

    def _finish_provenance_records(
        mut self,
    ) raises OperationFailure -> List[UInt8]:
        if not self._progress.is_cyclic():
            return self._progress.finish_contiguous_records()
        var last = self._progress.finish_cyclic_last_step()
        var loss_bits: List[UInt64]
        try:
            loss_bits = self._trainer.download_last_loss_bits()
        except error:
            raise model_trainer_failure(error)
        ref pair = self._context.pairs[last.pair_index]
        var record = step_record_from_loss_bits(
            ordinal=pair.ordinal_spelling,
            input=pair.input_ref,
            target=pair.target_ref,
            before=last.before_generation,
            after=last.after_generation,
            loss_bits=loss_bits,
        )
        return encode_single_step_records(record)

    def finish(
        mut self, request: EngineRequest
    ) raises OperationFailure -> PreparedGraphArtifacts:
        var records = self._finish_provenance_records()
        var saved: ModelCheckpointPublication
        try:
            saved = self._trainer.publish_checkpoint(
                self._context.configuration
            )
        except error:
            raise model_trainer_error(error)
        if saved.update_count != self._count:
            raise OperationFailure(1, False, "train_terminal_count_mismatch")
        var parameter_bytes = saved.parameters.bytes()
        var final_count = saved.update_count
        var final_generation = self._trainer.parameter_generation_id()
        return assemble_training_checkpoint_artifacts(
            request,
            parameter_bytes,
            saved^.into_optimizer(),
            "unknown_train_output",
            self._source_configuration,
            self._before_members,
            self._source_generation,
            final_generation,
            self._source_count,
            final_count,
            self._context.freeze_reference,
            Optional(_json_value(records)),
        )


def _open_prepared_cpu_train_owner[
    dtype: DType
](
    var setup: _AdmittedTrainSetup, inputs: List[RunnerInputPayload]
) raises OperationFailure -> PreparedModelTrain[CpuOptimizerOps[dtype]]:
    var trainer = open_cpu_trainer[dtype](
        setup.state.parameters,
        setup.workload,
        setup.admission.value().configuration,
        setup.state.optimizer,
        setup.continuity,
    )
    return PreparedModelTrain[CpuOptimizerOps[dtype]](trainer^, setup^, inputs)


def prepare_cpu_train_owner[
    dtype: DType
](
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var admission: TrainAdmission,
) raises OperationFailure -> PreparedModelTrain[CpuOptimizerOps[dtype]]:
    var setup = _admit_train_setup(request, inputs, admission^)
    return _open_prepared_cpu_train_owner[dtype](setup^, inputs)


def _open_prepared_gpu_train_owner[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    var setup: _AdmittedTrainSetup,
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> PreparedModelTrain[MaxGpuOptimizerOps[dtype]]:
    comptime if has_accelerator():
        var device = resolved.resolve_gpu_device(request)
        var trainer = open_gpu_trainer[dtype](
            setup.state.parameters,
            setup.workload,
            setup.admission.value().configuration,
            setup.state.optimizer,
            setup.continuity,
            device,
        )
        return PreparedModelTrain[MaxGpuOptimizerOps[dtype]](
            trainer^, setup^, inputs
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def prepare_gpu_train_owner[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var admission: TrainAdmission,
) raises OperationFailure -> PreparedModelTrain[MaxGpuOptimizerOps[dtype]]:
    comptime if has_accelerator():
        _ = resolved.resolve_gpu_device(request)
        var setup = _admit_train_setup(request, inputs, admission^)
        return _open_prepared_gpu_train_owner[dtype](
            resolved, request, setup^, inputs
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _run_one_shot_train[
    Ops: ModelOptimizerOps
](
    request: EngineRequest, var prepared: PreparedModelTrain[Ops]
) raises OperationFailure -> PreparedGraphArtifacts:
    _ = prepared.run(request, prepared.work_limit())
    return prepared.finish(request)


def _dispatch_train_dtype[
    dtype: DType
](
    resolved: ExecutionTarget,
    request: EngineRequest,
    var setup: _AdmittedTrainSetup,
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> PreparedGraphArtifacts:
    if resolved.is_cpu():
        return _run_one_shot_train(
            request, _open_prepared_cpu_train_owner[dtype](setup^, inputs)
        )
    comptime if has_accelerator():
        return _run_one_shot_train(
            request,
            _open_prepared_gpu_train_owner[dtype](
                resolved, request, setup^, inputs
            ),
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def prepare_train_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Execute CPU or MAX GPU multi-step train and publish checkpoint."""
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    var admission = admit_train(request)
    var setup = _admit_train_setup(request, inputs, admission^)
    var compute = setup.execution.compute_data_type().identifier()
    if compute == "bf16":
        return _dispatch_train_dtype[DType.bfloat16](
            resolved, request, setup^, inputs
        )
    if compute == "fp32":
        return _dispatch_train_dtype[DType.float32](
            resolved, request, setup^, inputs
        )
    raise _unimplemented("unsupported_train_compute_dtype")
