"""Shared custody and failure observations for forward time-budget collection."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

from ..adaptive.adaptive_checkpoints import CheckpointWriter, checkpoint_writer
from ..adaptive.adaptive_history import (
    IdentityObservation,
    change_identities,
    machine_setup_record,
    retain_history,
    scope_identity,
)
from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_object
from ..publication.wall_observation import prepend_session_loads, session_load_identity

if TYPE_CHECKING:
    from ..measurement.measurement_execution import MeasurementContext

type ExecuteSample = Callable[[MeasurementContext, JsonObject, JsonObject, int], JsonObject]
type ObserveBoundary = Callable[[JsonObject, JsonObject, JsonObject], JsonObject]


def raise_with_completed_loads(
    context: MeasurementContext, error: BenchmarkError, samples: list[JsonValue]
) -> NoReturn:
    """Re-raise a failed session, carrying the completed sessions' load-to-READY observations."""
    if not samples:
        raise error
    augmented = prepend_session_loads(
        error, context.store.root, context.bundle, samples, session_load_identity(context)
    )
    if augmented is error:
        raise error
    raise augmented from error


@dataclass(frozen=True, slots=True)
class SessionCustody:
    """Lock, identities, history and checkpoints every forward-session point retains."""

    lock: JsonObject
    started: int
    history: list[JsonValue]
    checkpoints: CheckpointWriter
    metadata: JsonObject


def open_session_custody(context: MeasurementContext, boundary: ObserveBoundary) -> SessionCustody:
    """Bind the first boundary, scope and change identities, history and checkpoint writer."""
    parameters = require_object(context.plan.measurement_parameters, "parameters")
    lock = require_object(context.lock, "held common lock")
    started = time.perf_counter_ns()
    first = boundary(context.cell.requested_execution, context.binding, lock)
    identity = scope_identity(context.cell.requested_execution, context.profile, parameters)
    identities = change_identities(
        parameters,
        context.binding,
        context.cell.requested_execution,
        context.profile,
        IdentityObservation(machine_setup_record(first)),
    )
    history = context.history or []
    retain_history(history)
    revision = context.store.load_queue()["revision"]
    checkpoints = checkpoint_writer(context, identity, identities, revision)
    return SessionCustody(
        lock,
        started,
        history,
        checkpoints,
        {
            "scope_sha256": identity,
            "change_identities": identities,
            "prior_measurements": history,
            "machine_setup": machine_setup_record(first),
            "initial_boundary": first,
            "attempt_id": context.attempt_id,
            "queue_revision": revision,
            "history_head": checkpoints.predecessor,
            "history_store_root": str(context.store.root.resolve()),
            "started_ns": started,
            "completed_ns": None,
            "comparison": None,
        },
    )
