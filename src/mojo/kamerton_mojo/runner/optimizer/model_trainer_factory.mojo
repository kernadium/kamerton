"""CPU and MAX GPU factory helpers for ModelTrainer."""

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import ModelEngine
from kamerton_mojo.optimizer.device.device_reset_authority import (
    _OptimizerDeviceContinuity,
)
from kamerton_mojo.optimizer.persistence_types import OptimizerStateAndLedger
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.optimizer.model_trainer import (
    ModelTrainer,
    model_trainer_error,
    model_trainer_failure,
)
from kamerton_mojo.runner.optimizer.optimizer_parameter_source import (
    _EngineParameterSource,
)


def open_cpu_trainer[
    dtype: DType
](
    source: _EngineParameterSource,
    workload: WorkloadConfiguration,
    configuration: ConfigurationRecord,
    candidate: OptimizerStateAndLedger,
    continuity: _OptimizerDeviceContinuity,
) raises OperationFailure -> ModelTrainer[CpuOptimizerOps[dtype]]:
    var engine: ModelEngine[CpuComputeBackend[dtype]]
    try:
        var backend = CpuComputeBackend[dtype](
            source._engine.model_configuration(), workload
        )
        engine = ModelEngine[CpuComputeBackend[dtype]](
            backend^, source._engine, workload
        )
    except error:
        raise model_trainer_failure(error)
    try:
        return ModelTrainer[CpuOptimizerOps[dtype]](
            engine^,
            CpuOptimizerOps[dtype](),
            source,
            configuration,
            candidate,
            continuity,
        )
    except error:
        raise model_trainer_error(error)


def open_gpu_trainer[
    dtype: DType
](
    source: _EngineParameterSource,
    workload: WorkloadConfiguration,
    configuration: ConfigurationRecord,
    candidate: OptimizerStateAndLedger,
    continuity: _OptimizerDeviceContinuity,
    device: PrivateMaxGpuDeviceSelection,
) raises OperationFailure -> ModelTrainer[MaxGpuOptimizerOps[dtype]]:
    var backend: MaxGpuComputeBackend[dtype]
    try:
        backend = MaxGpuComputeBackend[dtype](
            source._engine.model_configuration(),
            workload,
            device.native_ordinal,
            device.native_api,
        )
    except error:
        raise model_trainer_error(error)
    var engine: ModelEngine[MaxGpuComputeBackend[dtype]]
    try:
        engine = ModelEngine[MaxGpuComputeBackend[dtype]](
            backend^, source._engine, workload
        )
    except error:
        raise model_trainer_failure(error)
    try:
        return ModelTrainer[MaxGpuOptimizerOps[dtype]](
            engine^,
            MaxGpuOptimizerOps[dtype](),
            source,
            configuration,
            candidate,
            continuity,
        )
    except error:
        raise model_trainer_error(error)
