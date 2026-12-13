"""CPU structural receipts behind every engine-graph kernel loader, and small graph fixtures.

``engine.forward``, ``engine.backward`` and ``engine.predict`` compose the project kernel facades,
whose device IR lives in Triton modules that never execute on this host. ``install_graph_boundary``
replaces only those device-module loaders (and the executable-device predicate): the existing
activation fake (extended with the publication finite scan), the existing matrix-multiplication,
dtype-conversion, MSE and softmax-loss fakes, and one receipt module for the RMSNorm, residual and
dense launches that fills every declared output with ``RECEIPT_VALUE``. Kernel facades, leaf
caches, nonfinite phases and every engine transaction run unchanged. No numerical work is
done or claimed; the tensors live on the host on every machine, so the fixtures behave the same
where a GPU is visible.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.configuration import (
    AdmittedConfiguration,
    LossIdentity,
    plan_parameter_shapes,
)
from kamerton_triton.data_type import TensorView
from kamerton_triton.engine import ParameterRegistry
from kamerton_triton.engine._execution_route import compute_element_dtype
from kamerton_triton.engine.cache.activation_cache import ActivationCacheCandidate
from kamerton_triton.engine.forward import _execute_forward, _ForwardExecution
from kamerton_triton.engine.parameters._compute_parameters import create_compute_parameters
from kamerton_triton.kernels import KernelExecutionScope, _finite_scan
from kamerton_triton.kernels._nonfinite import (
    begin_nonfinite_phase,
    complete_nonfinite_phase,
)
from kamerton_triton.kernels.dense import dense as dense_module
from kamerton_triton.kernels.residual import residual as residual_module
from kamerton_triton.kernels.rms_norm import _rms_norm_support
from tests.kernels.activation import activation_test_support
from tests.kernels.activation.activation_test_support import FakeActivationModule
from tests.kernels.dtype_conversion import dtype_conversion_test_support
from tests.kernels.dtype_conversion.dtype_conversion_test_support import FakeDTypeConversionModule
from tests.kernels.kernel_launch_test_support import FakeKernel, FakeProductKernels
from tests.kernels.matrix_multiplication import matrix_multiplication_test_support
from tests.kernels.matrix_multiplication.matrix_multiplication_test_support import (
    FakeMatrixMultiplicationModule,
)
from tests.kernels.mean_squared_error import mean_squared_error_test_support
from tests.kernels.mean_squared_error.mean_squared_error_test_support import (
    FakeMeanSquaredErrorModule,
)
from tests.kernels.softmax_cross_entropy import softmax_cross_entropy_test_support
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    FakeSoftmaxCrossEntropyModule,
)
from tests.random_number_generation.parameter_initialization_test_support import torch_engine_device

RECEIPT_VALUE: Final = 0.5
PROJECTION_RECEIPT: Final = 0.25
GENERATION: Final = "a" * 64
BATCH: Final = "batch_0001"

_OUTPUT_ARGUMENTS: Final[dict[str, tuple[int, ...]]] = {
    "_rms_norm_forward_kernel": (3, 4, 5),
    "_rms_norm_input_gradient_kernel": (4,),
    "_rms_norm_scale_gradient_kernel": (3,),
    "_residual_forward_kernel": (2,),
    "_residual_backward_kernel": (1, 2),
    "_dense_bias_gradient_kernel": (1,),
}


def _clear(flag: torch.Tensor, **_keywords: object) -> None:
    flag.fill_(0)


def _scan(storage: torch.Tensor, flag: torch.Tensor, _count: int, **_keywords: object) -> None:
    if not bool(torch.isfinite(storage).all()):
        flag.fill_(1)


class StructuralGraphKernelModule(FakeProductKernels):
    """Record each RMSNorm, residual and dense launch and fill its declared outputs."""

    def __init__(self) -> None:
        self.launches: list[str] = []
        super().__init__(self._receipt("_strided_matrix_product_kernel", (3,)))
        self._clear_flag_kernel = FakeKernel(_clear)
        for name, outputs in _OUTPUT_ARGUMENTS.items():
            setattr(self, name, FakeKernel(self._receipt(name, outputs)))

    def _receipt(self, name: str, outputs: tuple[int, ...]) -> Callable[..., None]:
        def launch(*arguments: object, **_keywords: object) -> None:
            self.launches.append(name)
            for index in outputs:
                output = arguments[index]
                if output is not None:
                    assert isinstance(output, torch.Tensor)
                    output.fill_(RECEIPT_VALUE)

        return launch


class ScanningActivationModule(FakeActivationModule):
    """The activation fake plus the finite-scan kernels; both loaders resolve to it."""

    def __init__(self) -> None:
        super().__init__()
        self._scan_fp32_nonfinite_kernel = FakeKernel(_scan)


@dataclass(frozen=True, slots=True)
class GraphBoundary:
    """The installed fakes, kept so a test can read what was launched."""

    structural: StructuralGraphKernelModule
    activation: FakeActivationModule
    matrix: FakeMatrixMultiplicationModule
    conversion: FakeDTypeConversionModule
    squared_error: FakeMeanSquaredErrorModule
    cross_entropy: FakeSoftmaxCrossEntropyModule


def install_graph_boundary(
    monkeypatch: pytest.MonkeyPatch,
    *,
    matrix: FakeMatrixMultiplicationModule | None = None,
    squared_error: FakeMeanSquaredErrorModule | None = None,
) -> GraphBoundary:
    """Replace every graph kernel loader with its fake; nothing else in the engine changes."""

    structural = StructuralGraphKernelModule()
    monkeypatch.setattr(_rms_norm_support, "load_kernel_module", lambda: structural)
    monkeypatch.setattr(dense_module, "_load_kernel_module", lambda: structural)
    monkeypatch.setattr(residual_module, "_load_kernel_module", lambda: structural)
    activation = activation_test_support.install_fake_route(monkeypatch, ScanningActivationModule())
    monkeypatch.setattr(_finite_scan, "load_kernel_module", lambda: activation)
    return GraphBoundary(
        structural,
        activation,
        matrix_multiplication_test_support.install_fake_route(monkeypatch, matrix),
        dtype_conversion_test_support.install_fake_route(monkeypatch),
        mean_squared_error_test_support.install_fake_route(monkeypatch, squared_error),
        softmax_cross_entropy_test_support.install_fake_route(monkeypatch),
    )


def admit(tensor: torch.Tensor) -> TensorView:
    """Admit one fresh canonical host tensor."""

    return torch_backend.admit_contiguous_tensor(tensor)


def graph_parameters(configuration: AdmittedConfiguration) -> ParameterRegistry:
    """One fresh fp32 registry in the configuration's canonical plan order."""

    plan = plan_parameter_shapes(configuration.model_configuration)
    anchor = admit(torch.zeros((1,), dtype=torch.float32))
    views = tuple(
        admit(torch.full(descriptor.shape.dimensions, 1.0 + index / 8, dtype=torch.float32))
        for index, descriptor in enumerate(plan)
    )
    return ParameterRegistry._create(plan, views, GENERATION, torch_engine_device(anchor))


def graph_input(configuration: AdmittedConfiguration) -> TensorView:
    """One fp32 graph input of the configured batch and input width."""

    shape = (
        configuration.require_workload().batch_size,
        configuration.model_configuration.input_width,
    )
    return admit(torch.full(shape, 0.5, dtype=torch.float32))


def graph_target(configuration: AdmittedConfiguration) -> TensorView:
    """One source target of the configured loss: fp32 values or uint32 class indices."""

    workload = configuration.require_workload(loss_required=True)
    output_width = configuration.model_configuration.output_width
    if workload.loss_identity is LossIdentity.MEAN_SQUARED_ERROR:
        return admit(torch.full((workload.batch_size, output_width), 0.25, dtype=torch.float32))
    indices = [row % output_width for row in range(workload.batch_size)]
    return admit(torch.tensor(indices, dtype=torch.uint32))


def forward_candidate(
    configuration: AdmittedConfiguration,
    parameters: ParameterRegistry,
    input_tensor: TensorView,
) -> ActivationCacheCandidate:
    """Run the private graph forward once and return its unpublished cache candidate."""

    phase = begin_nonfinite_phase(input_tensor)
    compute = create_compute_parameters(parameters, compute_element_dtype(configuration), phase)
    execution = _ForwardExecution(
        configuration.configuration_sha256,
        configuration,
        compute,
        KernelExecutionScope(BATCH, parameters.parameter_generation_id),
        phase,
        parameters.device_operations,
    )
    candidate = _execute_forward(execution, input_tensor)
    complete_nonfinite_phase(phase, "engine graph test candidate")
    return candidate


def matrix_result_shapes(boundary: GraphBoundary) -> list[tuple[int, ...]]:
    """The result shape of every recorded multiplication launch, in launch order."""

    shapes: list[tuple[int, ...]] = []
    for call in boundary.matrix.calls:
        result = call[2]
        assert isinstance(result, torch.Tensor)
        shapes.append(tuple(result.shape))
    return shapes


def host_values(view: TensorView) -> list[float]:
    """Read one admitted view's logical values in row-major order."""

    return [float(value) for value in torch_backend.logical_tensor(view).reshape(-1).tolist()]
