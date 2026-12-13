"""Existing ordinary failure taxonomy for native optimizer codecs and numerical transitions."""

from kamerton_mojo.optimizer.errors import OptimizerStateError
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)


def optimizer_failure(
    error: OptimizerStateError, numerical: Bool = False
) -> OperationFailure:
    if (
        error == OptimizerStateError.nonfinite_parameter_value
        or error == OptimizerStateError.nonfinite_state_value
        or error == OptimizerStateError.nonfinite_gradient_value
        or error == OptimizerStateError.nonfinite_update_value
    ):
        return OperationFailure(3, False, error.identifier())
    if numerical:
        return OperationFailure(1, False, error.identifier())
    if (
        error.compatibility_mismatch_field() != ""
        or error == OptimizerStateError.parameter_generation_mismatch
        or error == OptimizerStateError.optimizer_variant_mismatch
        or error == OptimizerStateError.invalid_state_value
        or error == OptimizerStateError.invalid_freeze_selection
    ):
        return _usage(error.identifier())
    return _io(error.identifier())
