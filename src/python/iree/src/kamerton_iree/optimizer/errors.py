"""Typed refusals for python_iree optimizer-state lifecycle operations."""

from enum import StrEnum


class OptimizerStateErrorCode(StrEnum):
    """Stable reasons why no complete optimizer-state update was published."""

    OPTIMIZER_NOT_CONFIGURED = "optimizer_not_configured"
    INVALID_OPTIMIZER_STATE = "invalid_optimizer_state"
    INVALID_ARTIFACT = "invalid_artifact"


class OptimizerStateError(RuntimeError):
    """Refuse optimizer-state operations without exposing a partial candidate."""

    def __init__(self, code: OptimizerStateErrorCode, message: str) -> None:
        self.code = code
        super().__init__(message)


__all__ = ["OptimizerStateError", "OptimizerStateErrorCode"]
