"""Reset-event, generation-ledger, plan, and cohort authentication."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from kamerton_canonical.runner.protocol.initialization_record import encode_initialization_record
from kamerton_python_shared.configuration.metadata import ModelDimensions
from kamerton_python_shared.neuron_reset.ledger import (
    require_completed_cohort_bindings,
    require_completed_ledger_advance,
)
from kamerton_python_shared.neuron_reset.material import ResetMaterialError

from .errors import (
    CompletedResetValidationRule,
    DiagnosticError,
    completed_reset_failure,
)
from .reset_plan import DiagnosticNeuronCoordinate, DiagnosticResetPlan
from .reset_primitives import (
    MAXIMUM_RESET_GENERATION,
    is_lower_sha256,
)
from .reset_records import (
    CompletedResetEventSliceSnapshot,
    CompletedResetEventSnapshot,
    CompletedResetStateSnapshot,
    CompletedResetValidationContext,
)


class _ResetModelConfiguration(Protocol):
    @property
    def model_configuration(self) -> ModelDimensions: ...


class _ResetLedgerContext(Protocol):
    @property
    def before(self) -> CompletedResetStateSnapshot: ...

    @property
    def after(self) -> CompletedResetStateSnapshot: ...

    @property
    def reset_event(self) -> CompletedResetEventSnapshot: ...

    @property
    def configuration(self) -> _ResetModelConfiguration: ...


class _PlanBinding(Protocol):
    @property
    def selections(self) -> tuple[object, ...]: ...

    @property
    def policy_identity_sha256(self) -> str: ...


def require_action_identity(event: CompletedResetEventSnapshot, expected: str) -> None:
    """Require the trusted action before reading later initialization/plan evidence."""

    if not is_lower_sha256(expected) or event.action_identity_sha256 != expected:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_ACTION_IDENTITY,
            "reset event does not bind the trusted action identity",
        )


def require_plan_event_fields(
    event: CompletedResetEventSnapshot,
    plan: _PlanBinding,
    expected: tuple[Callable[[], str], Callable[[], str], Callable[[], str], Callable[[], str]],
    additional_mismatch: Callable[[], bool],
) -> None:
    """One common binding check; native initialization/configuration checks stay explicit."""

    seed, variant, before_variant, after_variant = expected
    if (
        type(event.selected_slices) is not tuple
        or len(event.selected_slices) != len(plan.selections)
        or event.policy_identity_sha256 != plan.policy_identity_sha256
        or event.parameter_seed != seed()
        or additional_mismatch()
        or event.optimizer_variant_id != variant()
        or event.optimizer_variant_id != before_variant()
        or event.optimizer_variant_id != after_variant()
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_PLAN_BINDING,
            "reset event does not bind the plan, policy, seed, or optimizer",
        )


def _require_plan_bindings(context: CompletedResetValidationContext) -> None:
    event = context.reset_event
    optimizer = context.configuration.optimizer_configuration
    if optimizer is None:
        raise completed_reset_failure(
            CompletedResetValidationRule.INPUT_AUTHENTICATION,
            "completed reset requires an optimizer configuration",
        )
    plan = context.reset_plan
    try:
        valid_plan = (
            type(plan) is DiagnosticResetPlan
            and plan.advisory_only is True
            and plan.configuration_sha256 == context.configuration_sha256
            and is_lower_sha256(plan.inspection_identity_sha256)
            and is_lower_sha256(plan.policy_identity_sha256)
            and type(plan.selections) is tuple
            and bool(plan.selections)
            and all(type(item) is DiagnosticNeuronCoordinate for item in plan.selections)
            and plan.selections == tuple(sorted(plan.selections))
            and len(set(plan.selections)) == len(plan.selections)
        )
    except (AttributeError, TypeError, ValueError) as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_PLAN_BINDING,
            "completed reset plan is malformed",
        ) from error
    if not valid_plan:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_PLAN_BINDING,
            "completed reset requires one sorted, unique advisory selection set",
        )
    require_action_identity(event, context.expected_action_identity_sha256)
    expected_seed = context.initialization_record.parameter_seed
    require_plan_event_fields(
        event,
        plan,
        (
            lambda: expected_seed,
            lambda: optimizer.optimizer_variant,
            lambda: context.before.optimizer_variant_id,
            lambda: context.after.optimizer_variant_id,
        ),
        lambda: False,
    )


def require_generation_joins(
    event: CompletedResetEventSnapshot,
    before: CompletedResetStateSnapshot,
    after: CompletedResetStateSnapshot,
) -> None:
    """Check only the common event-to-captured-state generation joins."""

    if event.pre_parameter_generation_id == event.post_parameter_generation_id:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_GENERATION_BINDING,
            "completed reset must change the authenticated parameter generation",
        )
    if (
        event.pre_parameter_generation_id != before.parameter_generation_id
        or event.post_parameter_generation_id != after.parameter_generation_id
        or event.pre_ledger_sha256 != before.ledger.payload_sha256
        or event.post_ledger_sha256 != after.ledger.payload_sha256
        or event.initialization_identity_sha256 != before.ledger.initialization_identity_sha256
        or event.initialization_identity_sha256 != after.ledger.initialization_identity_sha256
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_GENERATION_BINDING,
            "reset event does not bind the generations, ledgers, or lineage",
        )


def event_slice_matches(
    item: CompletedResetEventSliceSnapshot,
    coordinate: tuple[int, int],
    dimensions: tuple[int, int],
) -> bool:
    """Compare an event slice with the consumer-owned plan and model dimensions."""

    return (
        item.block_number == coordinate[0]
        and item.intermediate_index == coordinate[1]
        and 0 <= item.block_number < dimensions[0]
        and 0 <= item.intermediate_index < dimensions[1]
        and 1 <= item.reset_generation <= MAXIMUM_RESET_GENERATION
    )


def require_slice_digests(item: CompletedResetEventSliceSnapshot) -> None:
    """Require the three actual retained material digests, without regenerating them."""

    if not all(
        is_lower_sha256(value)
        for value in (
            item.up_projection_row_sha256,
            item.gate_projection_row_sha256,
            item.down_projection_column_sha256,
        )
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_SLICE_DIGEST,
            "reset event slice digests are not lowercase SHA-256 values",
        )


def _require_generation_bindings(context: CompletedResetValidationContext) -> None:
    event = context.reset_event
    identities = (
        event.pre_parameter_generation_id,
        event.post_parameter_generation_id,
        event.pre_ledger_sha256,
        event.post_ledger_sha256,
        event.initialization_identity_sha256,
    )
    if not all(is_lower_sha256(value) for value in identities):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_GENERATION_BINDING,
            "reset event generation identities are malformed",
        )
    require_generation_joins(event, context.before, context.after)
    if (
        event.initialization_identity_sha256
        != hashlib.sha256(encode_initialization_record(context.initialization_record)).hexdigest()
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_GENERATION_BINDING,
            "reset event does not bind the generations, ledgers, or lineage",
        )


def _require_slice(
    context: CompletedResetValidationContext,
    index: int,
) -> tuple[int, int]:
    model = context.configuration.model_configuration
    coordinate = context.reset_plan.selections[index]
    item = context.reset_event.selected_slices[index]
    if (
        type(item) is not CompletedResetEventSliceSnapshot
        or type(item.block_number) is not int
        or type(item.intermediate_index) is not int
        or type(item.update_cohort_ordinal) is not int
        or type(item.reset_generation) is not int
        or not event_slice_matches(
            item,
            (coordinate.block_number, coordinate.intermediate_index),
            (model.block_count, model.intermediate_width),
        )
    ):
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_SLICE_INVENTORY,
            "reset event slice inventory disagrees with the advisory plan",
        )
    require_slice_digests(item)
    return coordinate.block_number, coordinate.intermediate_index


def require_ledger_advance(
    context: _ResetLedgerContext,
    coordinates: tuple[tuple[int, int], ...],
) -> None:
    try:
        require_completed_ledger_advance(
            (
                (entry.block_number, entry.intermediate_index, entry.reset_generation)
                for entry in context.before.ledger.entries
            ),
            (
                (entry.block_number, entry.intermediate_index, entry.reset_generation)
                for entry in context.after.ledger.entries
            ),
            coordinates,
        )
    except ResetMaterialError as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.LEDGER_ADVANCE, str(error)
        ) from error


def require_cohort_bindings(context: _ResetLedgerContext) -> None:
    generations = {
        (entry.block_number, entry.intermediate_index): entry.reset_generation
        for entry in context.after.ledger.entries
    }
    model = context.configuration.model_configuration
    try:
        require_completed_cohort_bindings(
            model,
            generations,
            (
                (
                    item.block_number,
                    item.intermediate_index,
                    item.update_cohort_ordinal,
                    item.reset_generation,
                )
                for item in context.reset_event.selected_slices
            ),
        )
    except ResetMaterialError as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_COHORT_BINDING, str(error)
        ) from error


@dataclass(frozen=True, slots=True)
class ResetEventChecks[Context]:
    """Native plan/generation/slice admission, retaining the original exception boundary."""

    plan: Callable[[Context], None]
    generation: Callable[[Context], None]
    slice: Callable[[Context, int], tuple[int, int]]
    caught_errors: tuple[type[Exception], ...]


def require_captured_event_bindings[Context: _ResetLedgerContext](
    context: Context, checks: ResetEventChecks[Context]
) -> None:
    """The sole ordered event, slice, ledger and cohort validation sequence."""

    try:
        checks.plan(context)
        checks.generation(context)
        coordinates = tuple(
            checks.slice(context, index)
            for index in range(len(context.reset_event.selected_slices))
        )
        require_ledger_advance(context, coordinates)
        require_cohort_bindings(context)
    except DiagnosticError:
        raise
    except checks.caught_errors as error:
        raise completed_reset_failure(
            CompletedResetValidationRule.EVENT_PLAN_BINDING,
            "reset event fields are incomplete or malformed",
        ) from error


def require_event_bindings(context: CompletedResetValidationContext) -> None:
    """Authenticate the family's strict plan/generation/slice policy in the common sequence."""

    require_captured_event_bindings(
        context,
        ResetEventChecks(
            _require_plan_bindings,
            _require_generation_bindings,
            _require_slice,
            (AttributeError, IndexError, TypeError, ValueError),
        ),
    )
