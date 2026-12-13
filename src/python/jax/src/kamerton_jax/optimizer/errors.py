"""Typed refusals for atomic python_jax optimizer-state operations."""

from kamerton_python_shared.optimizer.checkpoint.storage_ports import StateTransferFailure
from kamerton_python_shared.optimizer.state.error_codes import OptimizerStateErrorCode


class OptimizerStateError(RuntimeError):
    """Refuse state construction without exposing a partial candidate."""

    def __init__(self, code: OptimizerStateErrorCode, message: str) -> None:
        super().__init__(message)
        self.code = code


class OptimizerParameterSourceError(RuntimeError):
    """Report failure to authenticate one complete parameter generation."""


class OptimizerDeviceOperationError(RuntimeError):
    """Report failure of one adapter-owned allocation/fill transaction."""


__all__ = ["OptimizerStateError", "OptimizerStateErrorCode"]


_CHECKPOINT_TRANSFER_FAILURE = StateTransferFailure(
    OptimizerStateError,
    OptimizerStateErrorCode.DEVICE_OPERATION_FAILED,
    (
        AttributeError,
        MemoryError,
        OptimizerDeviceOperationError,
        RuntimeError,
        TypeError,
        ValueError,
    ),
)
# python_jax allocation and checkpoint upload both retain the original six-error catch set.
_ALLOCATION_TRANSFER_FAILURE = _CHECKPOINT_TRANSFER_FAILURE
