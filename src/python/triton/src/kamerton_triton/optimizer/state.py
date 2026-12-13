"""Immutable device-resident OPT-STATE-001 structures."""

from dataclasses import dataclass
from typing import cast, final

from kamerton_python_shared.optimizer.state.custody import OptimizerStateTypes
from kamerton_python_shared.optimizer.state.values import (
    Binary32MomentFields,
    BlockwiseMomentFields,
    CohortAgeFields,
    OptimizerStateFields,
    ParameterMomentFields,
    StateTensorFields,
)

from kamerton_triton.configuration import OptimizerVariant, ParameterShapeDescriptor, TensorShape
from kamerton_triton.data_type import ElementDataType, TensorView

from .errors import OptimizerStateError
from .ports import MaterializedUniformViewReceipt, UploadedStateViewReceipt
from .program_ports import ExecutedOptimizerProgramReceipt
from .reset_program_ports import ExecutedOptimizerResetProgramReceipt
from .state_identity import OptimizerStateIdentity

type OptimizerStateTensorReceipt = (
    MaterializedUniformViewReceipt
    | UploadedStateViewReceipt
    | ExecutedOptimizerProgramReceipt
    | ExecutedOptimizerResetProgramReceipt
)


@final
@dataclass(frozen=True, slots=True)
class OptimizerStateTensor(
    StateTensorFields[TensorShape, ElementDataType, OptimizerStateTensorReceipt]
):
    """Own one named optimizer tensor through its completed device receipt."""

    def __post_init__(self) -> None:
        self._require_metadata(TensorShape, ElementDataType)
        receipt = self._receipt
        if type(receipt) is MaterializedUniformViewReceipt:
            if self._output_index != 0:
                raise TypeError("uniform state receipt has exactly one output")
        elif type(receipt) is UploadedStateViewReceipt:
            if self._output_index != 0:
                raise TypeError("uploaded state receipt has exactly one output")
        elif type(receipt) is ExecutedOptimizerProgramReceipt:
            if self._output_index >= len(receipt.tensor_views):
                raise TypeError("optimizer program state output index is invalid")
        elif type(receipt) is ExecutedOptimizerResetProgramReceipt:
            if self._output_index >= len(receipt.tensor_views):
                raise TypeError("optimizer reset state output index is invalid")
        else:
            raise TypeError("optimizer state tensor requires a completed device receipt")

    @property
    def tensor_view(self) -> TensorView:
        if type(self._receipt) in (MaterializedUniformViewReceipt, UploadedStateViewReceipt):
            direct_receipt = cast(
                MaterializedUniformViewReceipt | UploadedStateViewReceipt,
                self._receipt,
            )
            return direct_receipt.tensor_view
        program_receipt = cast(
            ExecutedOptimizerProgramReceipt | ExecutedOptimizerResetProgramReceipt,
            self._receipt,
        )
        return program_receipt.tensor_views[self._output_index]


@final
@dataclass(frozen=True, slots=True)
class Binary32MomentState(Binary32MomentFields[OptimizerStateTensor]):
    """Store one logical moment directly as binary32 device values."""


@final
@dataclass(frozen=True, slots=True)
class BlockwiseQ8MomentState(BlockwiseMomentFields[OptimizerStateTensor]):
    """Store one logical moment as q8 codes and one scale per 256-value block."""


type OptimizerMomentState = Binary32MomentState | BlockwiseQ8MomentState


@final
@dataclass(frozen=True, slots=True)
class OptimizerParameterMomentState(
    ParameterMomentFields[ParameterShapeDescriptor, OptimizerMomentState]
):
    """Own both raw moments for one canonical graph parameter."""


@final
@dataclass(frozen=True, slots=True)
class UpdateCohortAgeState(CohortAgeFields[OptimizerStateTensor]):
    """Own device numeric ages and the host successful-apply receipt metadata."""


@final
@dataclass(frozen=True, slots=True)
class OptimizerState(
    OptimizerStateFields[
        OptimizerVariant,
        OptimizerParameterMomentState,
        UpdateCohortAgeState,
        TensorView,
        OptimizerStateIdentity,
    ]
):
    """Publish one complete variant-tagged state bound to a parameter generation."""

    def __post_init__(self) -> None:
        if type(self.identity) is not OptimizerStateIdentity:
            raise TypeError("optimizer state lacks its compatibility identity")
        if (
            type(self._parameter_views) is not tuple
            or len(self._parameter_views) != len(self.parameter_states)
            or any(type(view) is not TensorView for view in self._parameter_views)
        ):
            raise TypeError("optimizer state lacks its exact retained parameter views")


_OPTIMIZER_STATE_TYPES: OptimizerStateTypes[
    TensorView, OptimizerStateTensor, OptimizerStateTensorReceipt, OptimizerMomentState
] = OptimizerStateTypes.bind(
    binary32_moment=Binary32MomentState,
    blockwise_moment=BlockwiseQ8MomentState,
    state_tensor=OptimizerStateTensor,
    view_type=TensorView,
    error_type=OptimizerStateError,
)


def _retained_parameter_views(state: OptimizerState) -> tuple[TensorView, ...]:
    """Return the process-local parameter owners joined to this optimizer state."""

    if type(state) is not OptimizerState:
        raise TypeError("optimizer state must be exact")
    return state._parameter_views


__all__ = [
    "Binary32MomentState",
    "BlockwiseQ8MomentState",
    "OptimizerMomentState",
    "OptimizerParameterMomentState",
    "OptimizerState",
    "OptimizerStateTensor",
    "UpdateCohortAgeState",
]
