"""Typed refusals for malformed or mismatched diagnostic evidence."""

from __future__ import annotations

from enum import StrEnum


class CompletedResetValidationRule(StrEnum):
    """Stable identities for each completed-reset refusal boundary."""

    INPUT_AUTHENTICATION = "diagnostics.completed_reset.input_authentication"
    SNAPSHOT_AUTHORITY = "diagnostics.completed_reset.snapshot_authority"
    SNAPSHOT_INVENTORY = "diagnostics.completed_reset.snapshot_inventory"
    SNAPSHOT_REPRESENTATION = "diagnostics.completed_reset.snapshot_representation"
    SNAPSHOT_PAYLOAD = "diagnostics.completed_reset.snapshot_payload"
    SNAPSHOT_FINITE_DOMAIN = "diagnostics.completed_reset.snapshot_finite_domain"
    LEDGER_DOMAIN = "diagnostics.completed_reset.ledger_domain"
    EVENT_ACTION_IDENTITY = "diagnostics.completed_reset.event_action_identity"
    EVENT_PLAN_BINDING = "diagnostics.completed_reset.event_plan_binding"
    EVENT_GENERATION_BINDING = "diagnostics.completed_reset.event_generation_binding"
    EVENT_SLICE_INVENTORY = "diagnostics.completed_reset.event_slice_inventory"
    EVENT_SLICE_DIGEST = "diagnostics.completed_reset.event_slice_digest"
    LEDGER_ADVANCE = "diagnostics.completed_reset.ledger_advance"
    EVENT_COHORT_BINDING = "diagnostics.completed_reset.event_cohort_binding"
    MATERIAL_REPLAY = "diagnostics.completed_reset.material_replay"
    UNTOUCHED_PARAMETER = "diagnostics.completed_reset.untouched_parameter"
    SELECTED_PARAMETER_MATERIAL = "diagnostics.completed_reset.selected_parameter_material"
    BINARY32_MOMENT_IMAGE = "diagnostics.completed_reset.binary32_moment_image"
    Q8_MOMENT_REPLAY = "diagnostics.completed_reset.q8_moment_replay"
    Q8_MOMENT_IMAGE = "diagnostics.completed_reset.q8_moment_image"
    COHORT_INVENTORY = "diagnostics.completed_reset.cohort_inventory"
    COHORT_VALUES = "diagnostics.completed_reset.cohort_values"


class DiagnosticError(ValueError):
    """One diagnostics contract or snapshot-authentication refusal."""

    def __init__(
        self,
        message: str,
        *,
        completed_reset_rule: CompletedResetValidationRule | None = None,
    ) -> None:
        super().__init__(message)
        self.completed_reset_rule = completed_reset_rule
        self.error_id = None if completed_reset_rule is None else completed_reset_rule.value


def completed_reset_failure(
    rule: CompletedResetValidationRule,
    message: str,
) -> DiagnosticError:
    """Construct one completed-reset refusal carrying its stable rule identity."""

    return DiagnosticError(message, completed_reset_rule=rule)
