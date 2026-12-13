"""Stable optimizer-state refusal reasons of the JAX and Triton engines."""

from enum import StrEnum


class OptimizerStateErrorCode(StrEnum):
    """Stable reasons why no complete optimizer state was published.

    Each engine raises them with its own exception class, so a refusal keeps its engine's type.
    """

    INVALID_CONFIGURATION = "invalid_configuration"
    INVALID_FREEZE_SELECTION = "invalid_freeze_selection"
    OPTIMIZER_NOT_CONFIGURED = "optimizer_not_configured"
    EXTENT_UNREPRESENTABLE = "extent_unrepresentable"
    PARAMETER_SOURCE_FAILED = "parameter_source_failed"
    PARAMETER_PLAN_MISMATCH = "parameter_plan_mismatch"
    GRADIENT_SCOPE_MISMATCH = "gradient_scope_mismatch"
    UPDATE_COUNT_OVERFLOW = "update_count_overflow"
    INVALID_PARAMETER_GENERATION = "invalid_parameter_generation"
    INVALID_ARTIFACT = "invalid_artifact"
    # PROTOCOL-001 train_and_reset_failure_rules.exit_3: a route observed NaN or infinity.
    NONFINITE_VALUE = "nonfinite_value"
    OPTIMIZER_STATE_MISMATCH = "optimizer_state_mismatch"
    DEVICE_OPERATION_FAILED = "device_operation_failed"
    DEVICE_RECEIPT_MISMATCH = "device_receipt_mismatch"
    OUTPUT_ALIASING = "output_aliasing"
    RESULT_PUBLICATION_FAILED = "result_publication_failed"
