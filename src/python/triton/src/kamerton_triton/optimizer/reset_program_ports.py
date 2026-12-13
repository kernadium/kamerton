"""Static device-program requests for one authenticated python_triton optimizer reset."""

from dataclasses import dataclass
from typing import final

from kamerton_python_shared.optimizer.program.metadata import OptimizerPortBoundary
from kamerton_python_shared.optimizer.program.receipts import ExecutedResetProgramReceipt
from kamerton_python_shared.optimizer.reset.metadata import (
    OptimizerResetProgramIdentity,
    ResetBinary32Fields,
    ResetCohortFields,
    ResetParameterFields,
    ResetQ8Fields,
)

from kamerton_triton.configuration import TensorShape
from kamerton_triton.data_type import TensorView

from .program_ports import OptimizerProgramOutputSpec

_RESET_BOUNDARY = OptimizerPortBoundary(
    view_type=TensorView,
    output_spec=OptimizerProgramOutputSpec,
)


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResetParameterRequest(
    ResetParameterFields[TensorView, TensorShape, OptimizerProgramOutputSpec]
):
    """Replace one complete matrix row or column from authenticated reset material."""

    _program_boundary = _RESET_BOUNDARY


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResetBinary32MomentsRequest(
    ResetBinary32Fields[TensorView, TensorShape, OptimizerProgramOutputSpec]
):
    """Zero one complete row or column in a resident binary32 moment pair."""

    _program_boundary = _RESET_BOUNDARY


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResetBlockwiseQ8MomentsRequest(
    ResetQ8Fields[TensorView, TensorShape, OptimizerProgramOutputSpec]
):
    """Reset all selected rows or columns and encode each intersecting q8 block once."""

    _program_boundary = _RESET_BOUNDARY


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class ResetCohortProductsRequest(
    ResetCohortFields[TensorView, TensorShape, OptimizerProgramOutputSpec]
):
    """Set one selected cohort's two resident product entries to positive one."""

    cohort_ordinal: int
    _program_boundary = _RESET_BOUNDARY

    def __post_init__(self) -> None:
        self._require_metadata()
        if (
            type(self.cohort_ordinal) is not int
            or not 0 <= self.cohort_ordinal < self.shape.checked_element_count
        ):
            raise self._program_boundary.error("reset cohort ordinal is outside its product shape")


type OptimizerResetProgramRequest = (
    ResetParameterRequest
    | ResetBinary32MomentsRequest
    | ResetBlockwiseQ8MomentsRequest
    | ResetCohortProductsRequest
)

_RECEIPT_TOKEN = object()


@final
class ExecutedOptimizerResetProgramReceipt(
    ExecutedResetProgramReceipt[OptimizerResetProgramRequest, TensorView],
    accept_token=lambda token: token is _RECEIPT_TOKEN,
):
    """Retain complete fresh reset outputs and their private adapter owners."""

    __slots__ = ()


_complete_optimizer_reset_program = ExecutedOptimizerResetProgramReceipt._bind_sealer(
    _RECEIPT_TOKEN
)


__all__ = [
    "ExecutedOptimizerResetProgramReceipt",
    "OptimizerResetProgramIdentity",
    "OptimizerResetProgramRequest",
    "ResetBinary32MomentsRequest",
    "ResetBlockwiseQ8MomentsRequest",
    "ResetCohortProductsRequest",
    "ResetParameterRequest",
]
