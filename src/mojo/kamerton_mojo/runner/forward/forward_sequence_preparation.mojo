"""Device-generic resident forward-sequence owner and runner."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_prediction import ModelPredictionOwner
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_request import ForwardAdmission
from kamerton_mojo.runner.forward.forward_sequence_execution import (
    PreparedForwardSequence,
    decode_forward_sequence_inputs,
    publish_forward_sequence,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _model_failure,
    _unimplemented,
)
from kamerton_mojo.runner.tensor_artifacts import _unpack_fp32_values
from kamerton_mojo.runner.types import EngineRequest


def _predict_model_sequence[
    Backend: ComputeBackend
](
    mut owner: ModelPredictionOwner[Backend],
    batch: List[Float32],
    identity: String,
) raises OperationFailure -> TensorView:
    try:
        return owner.predict_view(batch, identity)
    except error:
        raise _model_failure(error)


def _model_sequence_projection_count[
    Backend: ComputeBackend
](owner: ModelPredictionOwner[Backend]) -> UInt64:
    return owner.completed_projection_count()


comptime PreparedModelSequence[
    Backend: ComputeBackend
] = PreparedForwardSequence[
    ModelPredictionOwner[Backend],
    List[Float32],
    TensorView,
    _predict_model_sequence[Backend],
    _model_sequence_projection_count[Backend],
]


def _decode_sequence_batches(
    inputs: List[RunnerInputPayload], admission: ForwardAdmission
) raises OperationFailure -> List[List[Float32]]:
    var decoded = decode_forward_sequence_inputs(inputs, admission)
    var batches = List[List[Float32]](capacity=len(decoded))
    for index in range(len(decoded)):
        batches.append(_unpack_fp32_values(decoded[index]))
    return batches^


def prepare_model_sequence_owner[
    Backend: ComputeBackend
](
    var backend: Backend,
    inputs: List[RunnerInputPayload],
    engine: InitializedEngine,
    var admission: ForwardAdmission,
) raises OperationFailure -> PreparedModelSequence[Backend]:
    var batches = _decode_sequence_batches(inputs, admission)
    var workload = admission.configuration._workload.value()
    var owner: ModelPredictionOwner[Backend]
    try:
        owner = ModelPredictionOwner[Backend](backend^, engine, workload)
    except error:
        raise _model_failure(error)
    return PreparedModelSequence[Backend](owner^, batches^, admission^)


def prepare_cpu_sequence_owner[
    dtype: DType
](
    inputs: List[RunnerInputPayload],
    engine: InitializedEngine,
    var admission: ForwardAdmission,
) raises OperationFailure -> PreparedModelSequence[CpuComputeBackend[dtype]]:
    var model = admission.configuration.model_configuration()
    var workload = admission.configuration._workload.value()
    var backend = CpuComputeBackend[dtype](model, workload)
    return prepare_model_sequence_owner(backend^, inputs, engine, admission^)


def prepare_gpu_sequence_owner[
    dtype: DType
](
    target: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    engine: InitializedEngine,
    var admission: ForwardAdmission,
) raises OperationFailure -> PreparedModelSequence[MaxGpuComputeBackend[dtype]]:
    comptime if has_accelerator():
        var device = target.resolve_gpu_device(request)
        var model = admission.configuration.model_configuration()
        var workload = admission.configuration._workload.value()
        var backend: MaxGpuComputeBackend[dtype]
        try:
            backend = MaxGpuComputeBackend[dtype](
                model, workload, device.native_ordinal, device.native_api
            )
        except error:
            raise OperationFailure(1, False, String(error))
        return prepare_model_sequence_owner(
            backend^, inputs, engine, admission^
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")


def finish_model_sequence[
    Backend: ComputeBackend
](
    request: EngineRequest,
    mut prepared: PreparedModelSequence[Backend],
    allow_forward_prefix_finish: Bool = False,
) raises OperationFailure -> PreparedGraphArtifacts:
    var final = prepared.finish(allow_forward_prefix_finish)
    return publish_forward_sequence(request, final)


def _execute_prepared_sequence[
    Backend: ComputeBackend
](
    request: EngineRequest,
    var prepared: PreparedModelSequence[Backend],
) raises OperationFailure -> PreparedGraphArtifacts:
    _ = prepared.run(prepared.work_limit())
    return finish_model_sequence(request, prepared)


def prepare_forward_sequence(
    target: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var engine: InitializedEngine,
    var admission: ForwardAdmission,
) raises OperationFailure -> PreparedGraphArtifacts:
    var compute = (
        admission.configuration._execution.compute_data_type().identifier()
    )
    if target.is_cpu():
        if compute == "bf16":
            return _execute_prepared_sequence(
                request,
                prepare_cpu_sequence_owner[DType.bfloat16](
                    inputs, engine, admission^
                ),
            )
        if compute == "fp32":
            return _execute_prepared_sequence(
                request,
                prepare_cpu_sequence_owner[DType.float32](
                    inputs, engine, admission^
                ),
            )
        raise _unimplemented("unsupported_forward_compute_dtype")
    if compute != "bf16" and compute != "fp32":
        raise _unimplemented("unsupported_forward_compute_dtype")
    comptime if has_accelerator():
        if compute == "bf16":
            return _execute_prepared_sequence(
                request,
                prepare_gpu_sequence_owner[DType.bfloat16](
                    target, request, inputs, engine, admission^
                ),
            )
        return _execute_prepared_sequence(
            request,
            prepare_gpu_sequence_owner[DType.float32](
                target, request, inputs, engine, admission^
            ),
        )
    else:
        raise _unimplemented("max_gpu_accelerator_unavailable")
