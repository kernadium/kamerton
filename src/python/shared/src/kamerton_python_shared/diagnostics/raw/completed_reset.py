"""Failure-atomic read-only validation of one completed reset transaction."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from kamerton_canonical.configuration import plan_parameter_shapes
from kamerton_canonical.errors import CanonicalReferenceError
from kamerton_python_shared.initialization.lineage import authenticate_initialization_record

from .configuration_auth import reauthenticate_configuration
from .errors import (
    CompletedResetValidationRule,
    DiagnosticError,
    completed_reset_failure,
)
from .reset_event_auth import require_event_bindings
from .reset_postconditions import (
    require_cohort_postconditions,
    require_optimizer_postconditions,
    require_parameter_postconditions,
)
from .reset_records import (
    CompletedResetEventSnapshot,
    CompletedResetStateSnapshot,
    CompletedResetValidation,
    CompletedResetValidationContext,
    CompletedResetValidationRequest,
    ReadOnlyCompletedResetSnapshotSource,
)
from .reset_snapshot_auth import authenticate_material, require_snapshot_inventory


class _ResetSelections(Protocol):
    @property
    def selections(self) -> tuple[object, ...]: ...


class CapturedResetEvidence(Protocol):
    @property
    def before(self) -> CompletedResetStateSnapshot: ...

    @property
    def after(self) -> CompletedResetStateSnapshot: ...

    @property
    def reset_event(self) -> CompletedResetEventSnapshot: ...

    @property
    def reset_plan(self) -> _ResetSelections: ...


@dataclass(frozen=True, slots=True)
class CompletedResetEvidenceChecks[Context, Plan, Material]:
    """Native authentication/replay ports for the fixed read-only validation sequence."""

    snapshot: Callable[[Context, Plan, CompletedResetStateSnapshot, str], None]
    event: Callable[[Context], None]
    material: Callable[[Context], Material]
    parameter: Callable[[Context, Plan, Material], None]
    optimizer: Callable[[Context, Plan], None]
    cohort: Callable[[Context], None]


def validate_captured_reset[Context: CapturedResetEvidence, Plan, Material](
    context: Context, plan: Plan, checks: CompletedResetEvidenceChecks[Context, Plan, Material]
) -> CompletedResetValidation:
    """Run every reset check once in the retained order, without acquiring writable authority."""

    checks.snapshot(context, plan, context.before, "pre-reset")
    checks.snapshot(context, plan, context.after, "post-reset")
    checks.event(context)
    material = checks.material(context)
    checks.parameter(context, plan, material)
    checks.optimizer(context, plan)
    checks.cohort(context)
    return CompletedResetValidation(
        context.before.parameter_generation_id,
        context.after.parameter_generation_id,
        context.reset_event.payload_sha256,
        len(context.reset_plan.selections),
    )


def capture_reset_snapshots(
    before_source: ReadOnlyCompletedResetSnapshotSource,
    after_source: ReadOnlyCompletedResetSnapshotSource,
    caught_errors: tuple[type[Exception], ...],
) -> tuple[CompletedResetStateSnapshot, CompletedResetStateSnapshot, CompletedResetEventSnapshot]:
    """Capture actual native sources in order, without acquiring writable authority."""

    try:
        before = before_source.capture_authenticated()
        after = after_source.capture_authenticated()
    except DiagnosticError:
        raise
    except caught_errors as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.SNAPSHOT_AUTHORITY,
            "completed-reset snapshot source failed authenticated capture",
        ) from error
    if (
        type(before) is not CompletedResetStateSnapshot
        or type(after) is not CompletedResetStateSnapshot
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.SNAPSHOT_AUTHORITY,
            "completed-reset snapshot source returned no authenticated snapshot",
        )
    event = after.last_reset_event
    if event is None:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_GENERATION_BINDING,
            "post-reset snapshot does not retain a completed reset event",
        )
    return before, after, event


def validate_reset_request[Request](
    request: Request,
    validate: Callable[[Request], CompletedResetValidation],
    input_refusal_message: str,
) -> CompletedResetValidation:
    """Retain typed refusal ownership around a consumer's own admission boundary."""

    try:
        return validate(request)
    except DiagnosticError as error:
        if error.completed_reset_rule is not None:
            raise
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION,
            "completed-reset dependency returned an untyped diagnostic refusal",
        ) from error
    except (AttributeError, IndexError, OverflowError, TypeError, ValueError) as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION, input_refusal_message
        ) from error


def _capture(request: CompletedResetValidationRequest) -> CompletedResetValidationContext:
    try:
        configuration, configuration_sha256 = reauthenticate_configuration(
            request.configuration,
            "validate_completed_reset",
        )
        initialization_record, _ = authenticate_initialization_record(
            configuration, request.initialization_record
        )
    except (CanonicalReferenceError, DiagnosticError, ValueError) as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION,
            "completed-reset configuration authentication failed",
        ) from error
    before, after, event = capture_reset_snapshots(
        request.before, request.after, (AttributeError, RuntimeError, TypeError, ValueError)
    )
    return CompletedResetValidationContext(
        configuration,
        initialization_record,
        configuration_sha256,
        request.reset_plan,
        before,
        after,
        event,
        request.expected_action_identity_sha256,
        request.material_replay,
        request.q8_replay,
    )


def _validate(request: CompletedResetValidationRequest) -> CompletedResetValidation:
    if type(request) is not CompletedResetValidationRequest:
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION,
            "diagnostics.validate_completed_reset requires an exact request",
        )
    context = _capture(request)
    plan = plan_parameter_shapes(context.configuration.model_configuration)
    return validate_captured_reset(
        context,
        plan,
        CompletedResetEvidenceChecks(
            lambda captured, shapes, snapshot, role: require_snapshot_inventory(
                captured.configuration, captured.configuration_sha256, shapes, snapshot, role
            ),
            require_event_bindings,
            authenticate_material,
            require_parameter_postconditions,
            require_optimizer_postconditions,
            require_cohort_postconditions,
        ),
    )


def validate_completed_reset(
    request: CompletedResetValidationRequest,
) -> CompletedResetValidation:
    """Prove every postcondition without acquiring or consuming writable state."""

    return validate_reset_request(
        request, _validate, "completed-reset inputs failed exact snapshot authentication"
    )
