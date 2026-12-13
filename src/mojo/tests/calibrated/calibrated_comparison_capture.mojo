"""Capture actual CPU graph and optimizer outputs across all six V1 scenarios.

Every input comes from the authenticated retained V1 suite under
KAMERTON_ANSWERS_ROOT. Actual ModelEngine[CpuComputeBackend] and
ModelTrainer[CpuOptimizerOps] outputs are written create-once for the canonical
TOL-001 judge.
"""

from kamerton_mojo.configuration import (
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.optimizer.cpu_optimizer_ops import CpuOptimizerOps
from kamerton_mojo.runner.selftest.selftest_optimizer import (
    _JoinedModelOptimizerFixture,
    _prepare_cpu_optimizer_fixture,
)
from kamerton_mojo.runner.selftest.selftest_optimizer_fixture import (
    _PreparedOptimizerFixture,
)
from kamerton_mojo.runner.types import RunnerJsonValue
from tests.calibrated.calibrated_comparison_capture_model import (
    CalibratedCaptureTarget,
    run_calibrated_capture_cli,
)


struct _CpuCalibratedTarget(CalibratedCaptureTarget):
    comptime F32Backend = CpuComputeBackend[DType.float32]
    comptime BF16Backend = CpuComputeBackend[DType.bfloat16]
    comptime F32Ops = CpuOptimizerOps[DType.float32]
    comptime BF16Ops = CpuOptimizerOps[DType.bfloat16]

    @staticmethod
    def suite_name() -> String:
        return "calibrated_comparison_capture"

    @staticmethod
    def batch_prefix() -> String:
        return "graph"

    @staticmethod
    def graph_refusal_prefix() -> String:
        return "calibrated_cpu_graph"

    @staticmethod
    def optimizer_refusal_prefix() -> String:
        return "calibrated_cpu_optimizer"

    @staticmethod
    def mode_refusal() -> String:
        return "calibrated_cpu_capture_mode_refused"

    @staticmethod
    def open_bf16_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.BF16Backend:
        return CpuComputeBackend[DType.bfloat16](model, workload)

    @staticmethod
    def open_f32_backend(
        model: ModelConfiguration, workload: WorkloadConfiguration
    ) raises OperationFailure -> Self.F32Backend:
        return CpuComputeBackend[DType.float32](model, workload)

    @staticmethod
    def open_bf16_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.BF16Ops]:
        return _prepare_cpu_optimizer_fixture[DType.bfloat16](
            root, manifest, prepared
        )

    @staticmethod
    def open_f32_optimizer(
        root: String,
        manifest: RunnerJsonValue,
        mut prepared: _PreparedOptimizerFixture,
    ) raises OperationFailure -> _JoinedModelOptimizerFixture[Self.F32Ops]:
        return _prepare_cpu_optimizer_fixture[DType.float32](
            root, manifest, prepared
        )


def main() raises:
    run_calibrated_capture_cli[_CpuCalibratedTarget]()
