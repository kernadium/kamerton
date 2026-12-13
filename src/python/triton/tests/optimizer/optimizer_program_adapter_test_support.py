"""CPU structural doubles and exact requests for the optimizer program adapters.

Only the device boundary is replaced. ``FakeProgramModule`` stands in for the device programs
(``optimizer/device_program/programs.py`` and ``reset_programs.py`` are Triton modules that never
run on a CPU host and are never imported here): every launch is recorded with its grid,
positional arguments and keywords after ``strict_launch`` consumed the compile policy, and each
kernel writes one fixed structural marker (1, 2, ...) into each fresh output it owns. No optimizer
or codec arithmetic is reproduced. The executable-device predicate and current-stream completion
are the only other replaced seams; requests are built from exact CPU TensorViews.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
from kamerton_python_shared.optimizer.state.custody import CohortActivity

from kamerton_triton._internal import (
    optimizer_reset_adapter,
    optimizer_step_adapter,
    torch_backend,
)
from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import TensorView
from kamerton_triton.optimizer.program_ports import (
    AdamW32ParameterRequest,
    AdvanceCohortProductsRequest,
    HybridBlockwiseParameterRequest,
    ParameterUpdateScalars,
)
from kamerton_triton.optimizer.reset_program_ports import (
    ResetBinary32MomentsRequest,
    ResetBlockwiseQ8MomentsRequest,
    ResetCohortProductsRequest,
    ResetParameterRequest,
)
from tests.kernels.kernel_launch_test_support import strict_launch

# 300 elements span two 256-element launch blocks, so every grid rounds up and q8 has two scales.
UPDATE_SHAPE = (3, 100)
PRODUCT_COUNT = 5
COHORT_ACTIVITY = CohortActivity(bytes((1, 1, 0, 1, 1)))
# 600 q8 elements form three blocks; row 0 touches block 0 only, column 5 touches blocks 0 and 1.
Q8_RESET_SHAPE = (3, 200)
Q8_SCALE_COUNT = 3


@dataclass(frozen=True, slots=True)
class ProgramLaunch:
    """One recorded fake launch after the strict compile option was consumed."""

    kernel: str
    grid: tuple[int, ...]
    arguments: tuple[object, ...]
    keywords: dict[str, object]


@dataclass(frozen=True, slots=True)
class _KernelSignature:
    outputs: tuple[int, ...]
    status: int | None


_SIGNATURES = {
    "clear_status": _KernelSignature((), 0),
    "advance_cohort_products": _KernelSignature((2, 3), 4),
    "update_parameter": _KernelSignature((6, 7, 8), 9),
    "decode_blockwise_moments": _KernelSignature((4, 5), 6),
    "encode_active_blockwise_moments": _KernelSignature((6, 7, 8, 9), 10),
    "encode_blockwise_moments": _KernelSignature((2, 3, 4, 5), 6),
    "reset_parameter_slice": _KernelSignature((2,), 3),
    "reset_binary32_moment_slice": _KernelSignature((2, 3), 4),
    "zero_private_moment_slice": _KernelSignature((), None),
    "reset_cohort_products": _KernelSignature((2, 3), 4),
}


def launched_tensor(value: object) -> torch.Tensor:
    """Return one launch argument that must be a framework tensor."""

    if not isinstance(value, torch.Tensor):
        raise AssertionError("a fake program received a non-tensor where a tensor belongs")
    return value


class _RecordingKernel:
    def __init__(self, name: str, module: FakeProgramModule) -> None:
        self._name = name
        self._module = module

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        def launch(*arguments: object, **keywords: object) -> None:
            self._module.launches.append(ProgramLaunch(self._name, grid, arguments, keywords))
            self._module.execute(self._name, arguments)

        return strict_launch(launch)


class FakeProgramModule:
    """Every python_triton optimizer and reset kernel as a recording CPU structural double."""

    def __init__(self, *, refusing: str | None = None, failing: str | None = None) -> None:
        self.launches: list[ProgramLaunch] = []
        self._refusing = refusing
        self._failing = failing
        self._clear_status_kernel = _RecordingKernel("clear_status", self)
        self._advance_cohort_products_kernel = _RecordingKernel("advance_cohort_products", self)
        self._update_parameter_kernel = _RecordingKernel("update_parameter", self)
        self._decode_blockwise_moments_kernel = _RecordingKernel("decode_blockwise_moments", self)
        self._encode_active_blockwise_moments_kernel = _RecordingKernel(
            "encode_active_blockwise_moments", self
        )
        self._encode_blockwise_moments_kernel = _RecordingKernel("encode_blockwise_moments", self)
        self._reset_parameter_slice_kernel = _RecordingKernel("reset_parameter_slice", self)
        self._reset_binary32_moment_slice_kernel = _RecordingKernel(
            "reset_binary32_moment_slice", self
        )
        self._zero_private_moment_slice_kernel = _RecordingKernel("zero_private_moment_slice", self)
        self._reset_cohort_products_kernel = _RecordingKernel("reset_cohort_products", self)

    def execute(self, name: str, arguments: tuple[object, ...]) -> None:
        """Write structural markers and the status word exactly as configured."""

        if name == self._failing:
            raise RuntimeError("synthetic device-program failure")
        signature = _SIGNATURES[name]
        for marker, position in enumerate(signature.outputs, start=1):
            launched_tensor(arguments[position]).fill_(marker)
        if signature.status is not None:
            flag = launched_tensor(arguments[signature.status])
            if name == "clear_status":
                flag.fill_(0)
            elif name == self._refusing:
                flag.fill_(1)

    def kernels(self) -> list[tuple[str, tuple[int, ...]]]:
        """Return every launched kernel name with its grid, in launch order."""

        return [(launch.kernel, launch.grid) for launch in self.launches]

    def launch_of(self, kernel: str) -> ProgramLaunch:
        """Return the only launch of one kernel."""

        (launch,) = (item for item in self.launches if item.kernel == kernel)
        return launch


def install_program_boundary(
    monkeypatch: pytest.MonkeyPatch,
    programs: FakeProgramModule,
) -> list[TensorView]:
    """Route both adapters to the fake programs; return the anchors whose stream completed."""

    completed: list[TensorView] = []
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(torch_backend, "synchronize_current_stream", completed.append)
    monkeypatch.setattr(optimizer_step_adapter, "_load_program_module", lambda: programs)
    monkeypatch.setattr(
        optimizer_reset_adapter, "_load_program_modules", lambda: (programs, programs)
    )
    return completed


def fp32_view(shape: tuple[int, ...], fill: float = 0.25) -> TensorView:
    """Admit one fresh canonical fp32 CPU view."""

    return torch_backend.admit_contiguous_tensor(torch.full(shape, fill, dtype=torch.float32))


def code_view(shape: tuple[int, ...], fill: int = 7) -> TensorView:
    """Admit one fresh canonical uint8 CPU view."""

    return torch_backend.admit_contiguous_tensor(torch.full(shape, fill, dtype=torch.uint8))


def update_scalars() -> ParameterUpdateScalars:
    """Exact binary32 update values addressing cohorts 1..3 of five by division."""

    return ParameterUpdateScalars(
        element_count=300,
        cohort_base=1,
        cohort_divisor=100,
        cohort_modulus=1,
        cohort_by_modulus=False,
        apply_weight_decay=True,
        learning_rate=0.5,
        beta_one=0.5,
        beta_two=0.75,
        optimizer_epsilon=0.125,
        weight_decay=0.25,
    )


def products_request() -> AdvanceCohortProductsRequest:
    return AdvanceCohortProductsRequest(
        first_beta_product=fp32_view((PRODUCT_COUNT,), 0.5),
        second_beta_product=fp32_view((PRODUCT_COUNT,), 0.75),
        beta_one=0.5,
        beta_two=0.75,
        cohort_activity=COHORT_ACTIVITY,
    )


def adamw32_request() -> AdamW32ParameterRequest:
    return AdamW32ParameterRequest(
        parameter=fp32_view(UPDATE_SHAPE, 1.0),
        gradient=fp32_view(UPDATE_SHAPE, 0.5),
        first_moment=fp32_view(UPDATE_SHAPE, 0.25),
        second_moment=fp32_view(UPDATE_SHAPE, 0.125),
        first_beta_product=fp32_view((PRODUCT_COUNT,), 0.5),
        second_beta_product=fp32_view((PRODUCT_COUNT,), 0.75),
        shape=TensorShape(UPDATE_SHAPE),
        scalars=update_scalars(),
        cohort_activity=COHORT_ACTIVITY,
    )


def hybrid_request() -> HybridBlockwiseParameterRequest:
    return HybridBlockwiseParameterRequest(
        parameter=fp32_view(UPDATE_SHAPE, 1.0),
        gradient=fp32_view(UPDATE_SHAPE, 0.5),
        first_moment_code=code_view(UPDATE_SHAPE, 11),
        first_moment_scale=fp32_view((2,), 0.25),
        second_moment_code=code_view(UPDATE_SHAPE, 13),
        second_moment_scale=fp32_view((2,), 0.125),
        first_beta_product=fp32_view((PRODUCT_COUNT,), 0.5),
        second_beta_product=fp32_view((PRODUCT_COUNT,), 0.75),
        shape=TensorShape(UPDATE_SHAPE),
        scale_shape=TensorShape((2,)),
        scalars=update_scalars(),
        cohort_activity=COHORT_ACTIVITY,
    )


def parameter_row_request() -> ResetParameterRequest:
    return ResetParameterRequest(
        parameter=fp32_view((3, 4), 1.0),
        reset_values=fp32_view((4,), 0.5),
        shape=TensorShape((3, 4)),
        axis=0,
        fixed_index=1,
    )


def parameter_column_request() -> ResetParameterRequest:
    return ResetParameterRequest(
        parameter=fp32_view((3, 4), 1.0),
        reset_values=fp32_view((3,), 0.5),
        shape=TensorShape((3, 4)),
        axis=1,
        fixed_index=2,
    )


def binary32_row_request() -> ResetBinary32MomentsRequest:
    return ResetBinary32MomentsRequest(
        first_moment=fp32_view((3, 4), 0.25),
        second_moment=fp32_view((3, 4), 0.125),
        shape=TensorShape((3, 4)),
        axis=0,
        fixed_index=0,
    )


def binary32_column_request() -> ResetBinary32MomentsRequest:
    return ResetBinary32MomentsRequest(
        first_moment=fp32_view((3, 4), 0.25),
        second_moment=fp32_view((3, 4), 0.125),
        shape=TensorShape((3, 4)),
        axis=1,
        fixed_index=3,
    )


def q8_row_request() -> ResetBlockwiseQ8MomentsRequest:
    return ResetBlockwiseQ8MomentsRequest(
        first_moment_code=code_view(Q8_RESET_SHAPE, 11),
        first_moment_scale=fp32_view((Q8_SCALE_COUNT,), 0.25),
        second_moment_code=code_view(Q8_RESET_SHAPE, 13),
        second_moment_scale=fp32_view((Q8_SCALE_COUNT,), 0.125),
        shape=TensorShape(Q8_RESET_SHAPE),
        scale_shape=TensorShape((Q8_SCALE_COUNT,)),
        axis=0,
        fixed_indices=(0,),
        touched_blocks=(0,),
    )


def q8_column_request() -> ResetBlockwiseQ8MomentsRequest:
    return ResetBlockwiseQ8MomentsRequest(
        first_moment_code=code_view(Q8_RESET_SHAPE, 11),
        first_moment_scale=fp32_view((Q8_SCALE_COUNT,), 0.25),
        second_moment_code=code_view(Q8_RESET_SHAPE, 13),
        second_moment_scale=fp32_view((Q8_SCALE_COUNT,), 0.125),
        shape=TensorShape(Q8_RESET_SHAPE),
        scale_shape=TensorShape((Q8_SCALE_COUNT,)),
        axis=1,
        fixed_indices=(5,),
        touched_blocks=(0, 1),
    )


def cohort_products_request() -> ResetCohortProductsRequest:
    return ResetCohortProductsRequest(
        first_beta_product=fp32_view((4,), 0.5),
        second_beta_product=fp32_view((4,), 0.75),
        shape=TensorShape((4,)),
        cohort_ordinal=2,
    )


def logical_values(view: TensorView) -> list[float]:
    """Read one published view's logical values in row-major order (test inspection only)."""

    return [float(value) for value in torch_backend.logical_tensor(view).reshape(-1).tolist()]
