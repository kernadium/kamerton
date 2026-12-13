"""Capture actual MAX GPU graph and optimizer outputs across all six V1 scenarios.

Every input comes from the authenticated retained V1 suite under
KAMERTON_ANSWERS_ROOT. Actual ModelEngine[MaxGpuComputeBackend] and
ModelTrainer[MaxGpuOptimizerOps] outputs are written create-once for the canonical
TOL-001 judge.
"""

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine._internal.max_gpu_optimizer_ops import (
    MaxGpuOptimizerOps,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _io
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    _JoinedModelOptimizerFixture,
    _prepare_gpu_optimizer_fixture,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.calibrated.calibrated_comparison_capture_model import (
    CalibratedCaptureTarget,
    run_calibrated_capture_cli,
)


struct _GpuCalibratedTarget(CalibratedCaptureTarget):
    comptime F32Backend = MaxGpuComputeBackend[DType.float32]
    comptime BF16Backend = MaxGpuComputeBackend[DType.bfloat16]
    comptime F32Ops = MaxGpuOptimizerOps[DType.float32]
    comptime BF16Ops = MaxGpuOptimizerOps[DType.bfloat16]

    @staticmethod
    def suite_name() -> String:
        return "calibrated_comparison_capture_gpu"

    @staticmethod
    def batch_prefix() -> String:
        return "gpu"

    @staticmethod
    def graph_refusal_prefix() -> String:
        return "calibrated_gpu_graph"

    @staticmethod
    def optimizer_refusal_prefix() -> String:
        return "calibrated_gpu_optimizer"

    @staticmethod
    def mode_refusal() -> String:
        return "calibrated_gpu_capture_mode_refused"

    @staticmethod
    def open_bf16_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.BF16Backend:
        try:
            return MaxGpuComputeBackend[DType.bfloat16](
                model, workload, 0, "hip"
            )
        except error:
            raise _io("calibrated_gpu_graph_execution_refused:" + String(error))

    @staticmethod
    def open_f32_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.F32Backend:
        try:
            return MaxGpuComputeBackend[DType.float32](
                model, workload, 0, "hip"
            )
        except error:
            raise _io("calibrated_gpu_graph_execution_refused:" + String(error))

    @staticmethod
    def open_bf16_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.BF16Ops]:
        return _prepare_gpu_optimizer_fixture[DType.bfloat16](
            root, manifest, prepared, 0, "hip"
        )

    @staticmethod
    def open_f32_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.F32Ops]:
        return _prepare_gpu_optimizer_fixture[DType.float32](
            root, manifest, prepared, 0, "hip"
        )


def main() raises:
    run_calibrated_capture_cli[_GpuCalibratedTarget]()
