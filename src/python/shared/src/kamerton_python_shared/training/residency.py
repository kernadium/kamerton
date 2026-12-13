"""One complete-execution source-property projection, never device qualification."""

import hashlib
from collections.abc import Callable
from dataclasses import asdict
from typing import Literal

import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestedExecution
from kamerton_python_shared.route_selection import RouteIdentity, route_identity

type TrainingResidencyStatus = Literal["implemented", "not_started"]


def _ordered_executions(executions: tuple[RequestedExecution, ...]) -> list[RequestedExecution]:
    by_digest: dict[str, RequestedExecution] = {}
    for execution in executions:
        digest = hashlib.sha256(rfc8785.dumps(asdict(execution))).hexdigest()
        if digest in by_digest:
            raise ValueError("training residency requires unique complete execution routes")
        by_digest[digest] = execution
    return [by_digest[digest] for digest in sorted(by_digest)]


def project_training_state_residency(
    executions: tuple[RequestedExecution, ...], status: TrainingResidencyStatus
) -> list[dict[str, object]]:
    """The training declaration is a source property, not a device observation."""
    return [
        {"resolved_execution": asdict(execution), "status": status}
        for execution in _ordered_executions(executions)
    ]


def observe_selected_forward_routes(
    executions: tuple[RequestedExecution, ...],
    admitted_device: RouteIdentity,
    run_cycle: Callable[[RequestedExecution], None],
) -> list[dict[str, object]]:
    """One request authorizes one device. Every precision on it must actually finish the cycle."""
    rows: list[dict[str, object]] = []
    for execution in _ordered_executions(executions):
        selected = route_identity(execution) == admitted_device
        if selected:
            run_cycle(execution)
        rows.append(
            {
                "resolved_execution": asdict(execution),
                "status": "implemented" if selected else "not_started",
            }
        )
    return rows


def project_repeatability(
    residency: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Declare identical admitted routes, without discovery experiments.

    Residency supplies its unique digest-ordered complete routes. This default
    declaration is a target property, not evidence of matching independent runs.
    """
    return [
        {
            "resolved_execution": row["resolved_execution"],
            "declaration": "repeatable",
            "status": "not_assessed",
        }
        for row in residency
    ]
