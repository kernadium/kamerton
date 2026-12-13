"""Device-generic resident session operations; session owns no maths."""

from std.sys import has_accelerator

from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine._internal.model_optimizer_buffers import (
    ModelOptimizerOps,
)
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    PrivateMaxGpuVisibilityMapping,
    capture_private_max_gpu_visibility_mapping,
    require_current_private_max_gpu_visibility,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import (
    _admit_authenticated_forward,
    _adopt_forward_parameter_authority,
    _capture,
)
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.runner.forward.forward_sequence_request import (
    ForwardSequenceBound,
)
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    PreparedModelSequence,
    finish_model_sequence,
    prepare_cpu_sequence_owner,
    prepare_gpu_sequence_owner,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.native.native_forward_sequence_inputs import (
    capture_train_sequence_control,
)
from kamerton_mojo.runner.native.native_publication import _capture_inputs
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _admit_training_recipe_dtype,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.train.train_preparation import (
    PreparedModelTrain,
    prepare_cpu_train_owner,
    prepare_gpu_train_owner,
)
from kamerton_mojo.runner.train.train_request import (
    TrainAdmission,
    TrainAdmissionSurface,
    admit_train,
)
from kamerton_mojo.runner.train.train_sequence_control import (
    verify_train_session_allowance,
)
from kamerton_mojo.runner.types import EngineRequest


trait SessionOperation(Deinitable, Movable):
    """Single resident session operation contract for forward and train."""

    def run(
        mut self, request: EngineRequest, count: Int
    ) raises OperationFailure -> UInt64:
        ...

    def finish(
        mut self, request: EngineRequest
    ) raises OperationFailure -> PreparedGraphArtifacts:
        ...


def _capture_session_gpu_mapping(
    request: EngineRequest,
) raises OperationFailure -> PrivateMaxGpuVisibilityMapping:
    comptime if has_accelerator():
        return capture_private_max_gpu_visibility_mapping(request)
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _verify_session_gpu_mapping(
    mapping: Optional[PrivateMaxGpuVisibilityMapping],
    request: EngineRequest,
) raises OperationFailure:
    if not mapping:
        return
    comptime if has_accelerator():
        require_current_private_max_gpu_visibility(mapping.value(), request)


struct _TrainSessionPreflight(Movable):
    var admission: Optional[TrainAdmission]
    var control_payload: Optional[RunnerInputPayload]

    def __init__(
        out self,
        var admission: TrainAdmission,
        var control_payload: Optional[RunnerInputPayload],
    ):
        self.admission = Optional(admission^)
        self.control_payload = control_payload^


def _admit_session_train_preflight(
    request: EngineRequest,
    directory: String,
    work_limit: Int,
) raises OperationFailure -> _TrainSessionPreflight:
    var preflight = admit_train(request, TrainAdmissionSurface.session)
    if preflight.control_reference:
        var captured = capture_train_sequence_control(
            reference=preflight.control_reference.value(),
            directory=directory,
            pair_count=preflight.pair_count,
            expected_work_limit=work_limit,
        )
        preflight.step_count = captured.step_count
        return _TrainSessionPreflight(
            preflight^, Optional(captured^.into_payload())
        )
    verify_train_session_allowance(
        step_count=preflight.step_count, work_limit=work_limit
    )
    return _TrainSessionPreflight(preflight^, Optional[RunnerInputPayload]())


struct AdmittedSessionInputs(Movable):
    """Authenticated request inputs, execution target, and GPU visibility map."""

    var inputs: List[RunnerInputPayload]
    var target: ExecutionTarget
    var mapping: Optional[PrivateMaxGpuVisibilityMapping]
    var compute_dtype: String
    var train_admission: Optional[TrainAdmission]

    def __init__(
        out self,
        var inputs: List[RunnerInputPayload],
        target: ExecutionTarget,
        var mapping: Optional[PrivateMaxGpuVisibilityMapping],
        compute_dtype: String,
        var train_admission: Optional[TrainAdmission],
    ):
        self.inputs = inputs^
        self.target = target
        self.mapping = mapping^
        self.compute_dtype = compute_dtype
        self.train_admission = train_admission^

    def into_mapping(
        deinit self,
    ) -> Optional[PrivateMaxGpuVisibilityMapping]:
        return self.mapping^


def admit_session_inputs(
    request: EngineRequest,
    directory: String,
    work_limit: Int,
) raises OperationFailure -> AdmittedSessionInputs:
    _admit_training_recipe_dtype(request)
    var train_admission = Optional[TrainAdmission]()
    var precaptured_control = Optional[RunnerInputPayload]()
    if request.verb() == "train":
        var preflight = _admit_session_train_preflight(
            request, directory, work_limit
        )
        train_admission = Optional(preflight.admission.take())
        precaptured_control = Optional(
            preflight.control_payload.take()
        ) if preflight.control_payload else Optional[RunnerInputPayload]()
    var inputs = _capture_inputs(
        request, directory, ForwardSequenceBound.session, precaptured_control^
    )
    try:
        _ = _admit_dispatch_semantics(request, inputs)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    var target = ExecutionTarget.from_request(request)
    target.admit_route(request)
    var mapping = Optional[PrivateMaxGpuVisibilityMapping]()
    if not target.is_cpu():
        var captured = _capture_session_gpu_mapping(request)
        target = ExecutionTarget.max_gpu(Optional(captured.selection))
        mapping = captured^
    var compute = request.requested_execution().compute_dtype()
    return AdmittedSessionInputs(
        inputs^, target, mapping^, compute, train_admission^
    )


def _authenticate_forward_admission(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    work_limit: Int,
) raises OperationFailure -> ForwardAdmission:
    var admission = _admit_authenticated_forward(
        request, inputs, ForwardSequenceBound.session
    )
    if (
        admission.sequence_input_count < 1
        or admission.sequence_count != work_limit
    ):
        raise _usage("session_requires_matching_ordinary_forward_sequence")
    return admission^


def _capture_forward_source(
    inputs: List[RunnerInputPayload],
    admission: ForwardAdmission,
) raises OperationFailure -> InitializedEngine:
    var model = admission.configuration.model_configuration()
    var source = _capture(model, _payload(inputs, "parameters"))
    if admission.has_parameter_report:
        _adopt_forward_parameter_authority(inputs, model, source)
    return source^


struct ForwardSessionOperation[Backend: ComputeBackend](SessionOperation):
    """Resident forward-sequence session over a single ComputeBackend."""

    var _sequence: PreparedModelSequence[Self.Backend]
    var _mapping: Optional[PrivateMaxGpuVisibilityMapping]

    def __init__(
        out self,
        var sequence: PreparedModelSequence[Self.Backend],
        var mapping: Optional[PrivateMaxGpuVisibilityMapping],
    ):
        self._sequence = sequence^
        self._mapping = mapping^

    def run(
        mut self, request: EngineRequest, count: Int
    ) raises OperationFailure -> UInt64:
        _verify_session_gpu_mapping(self._mapping, request)
        var completed = self._sequence.run(count)
        _verify_session_gpu_mapping(self._mapping, request)
        return completed

    def finish(
        mut self, request: EngineRequest
    ) raises OperationFailure -> PreparedGraphArtifacts:
        _verify_session_gpu_mapping(self._mapping, request)
        return finish_model_sequence(request, self._sequence, True)


struct TrainSessionOperation[Ops: ModelOptimizerOps](SessionOperation):
    """Resident multi-step training session over one ModelOptimizerOps."""

    var _train: PreparedModelTrain[Self.Ops]
    var _mapping: Optional[PrivateMaxGpuVisibilityMapping]

    def __init__(
        out self,
        var train: PreparedModelTrain[Self.Ops],
        var mapping: Optional[PrivateMaxGpuVisibilityMapping],
    ):
        self._train = train^
        self._mapping = mapping^

    def run(
        mut self, request: EngineRequest, count: Int
    ) raises OperationFailure -> UInt64:
        """Delegate to PreparedModelTrain.run, which synchronizes device work before return."""
        _verify_session_gpu_mapping(self._mapping, request)
        var completed = self._train.run(request, count)
        _verify_session_gpu_mapping(self._mapping, request)
        return completed

    def finish(
        mut self, request: EngineRequest
    ) raises OperationFailure -> PreparedGraphArtifacts:
        _verify_session_gpu_mapping(self._mapping, request)
        return self._train.finish(request)


def open_cpu_forward_session[
    dtype: DType
](
    request: EngineRequest,
    var admitted: AdmittedSessionInputs,
    work_limit: Int,
) raises OperationFailure -> ForwardSessionOperation[CpuComputeBackend[dtype]]:
    var admission = _authenticate_forward_admission(
        request, admitted.inputs, work_limit
    )
    var source = _capture_forward_source(admitted.inputs, admission)
    var sequence = prepare_cpu_sequence_owner[dtype](
        admitted.inputs, source, admission^
    )
    var mapping = admitted^.into_mapping()
    _verify_session_gpu_mapping(mapping, request)
    return ForwardSessionOperation[CpuComputeBackend[dtype]](
        sequence^, mapping^
    )


def open_gpu_forward_session[
    dtype: DType
](
    request: EngineRequest,
    var admitted: AdmittedSessionInputs,
    work_limit: Int,
) raises OperationFailure -> ForwardSessionOperation[
    MaxGpuComputeBackend[dtype]
]:
    var admission = _authenticate_forward_admission(
        request, admitted.inputs, work_limit
    )
    var source = _capture_forward_source(admitted.inputs, admission)
    var sequence = prepare_gpu_sequence_owner[dtype](
        admitted.target, request, admitted.inputs, source, admission^
    )
    var mapping = admitted^.into_mapping()
    _verify_session_gpu_mapping(mapping, request)
    return ForwardSessionOperation[MaxGpuComputeBackend[dtype]](
        sequence^, mapping^
    )


def open_cpu_train_session[
    dtype: DType
](
    request: EngineRequest,
    var admitted: AdmittedSessionInputs,
) raises OperationFailure -> TrainSessionOperation[CpuOptimizerOps[dtype]]:
    var admission = admitted.train_admission.take()
    var train = prepare_cpu_train_owner[dtype](
        request, admitted.inputs, admission^
    )
    var mapping = admitted^.into_mapping()
    _verify_session_gpu_mapping(mapping, request)
    return TrainSessionOperation[CpuOptimizerOps[dtype]](train^, mapping^)


def open_gpu_train_session[
    dtype: DType
](
    request: EngineRequest,
    var admitted: AdmittedSessionInputs,
) raises OperationFailure -> TrainSessionOperation[MaxGpuOptimizerOps[dtype]]:
    var admission = admitted.train_admission.take()
    var train = prepare_gpu_train_owner[dtype](
        admitted.target, request, admitted.inputs, admission^
    )
    var mapping = admitted^.into_mapping()
    _verify_session_gpu_mapping(mapping, request)
    return TrainSessionOperation[MaxGpuOptimizerOps[dtype]](train^, mapping^)
