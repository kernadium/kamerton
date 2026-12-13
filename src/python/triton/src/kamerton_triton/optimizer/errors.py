"""Typed refusals for atomic Triton optimizer-state operations."""

from kamerton_python_shared.optimizer.checkpoint.storage_ports import StateTransferFailure
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode


class OptimizerStateError(RuntimeError):
    """Refuse optimizer-state construction without exposing a partial candidate."""

    def __init__(self, code: OptimizerStateErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class OptimizerParameterSourceError(RuntimeError):
    """Report failure to authenticate one complete engine parameter generation."""


class OptimizerDeviceOperationError(RuntimeError):
    """Report failure of one adapter-owned allocation/fill/completion transaction."""


_ALLOCATION_TRANSFER_FAILURE = StateTransferFailure(
    OptimizerStateError,
    OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
    (AttributeError, MemoryError, OptimizerDeviceOperationError, RuntimeError),
)
_CHECKPOINT_TRANSFER_FAILURE = StateTransferFailure(
    OptimizerStateError,
    OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
    (AttributeError, MemoryError, OptimizerDeviceOperationError, RuntimeError),
)

__all__ = ["OptimizerStateError", "OptimizerStateErrorCode"]
