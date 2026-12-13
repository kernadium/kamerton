"""Typed build/source property of python_triton under PROTOCOL-001.

This is not an observed device predicate or a performance/conformance result. The
ordinary train loop loads parameters/state once, advances native forward/backward/
optimizer transactions, and captures final state once. Scalar loss/status transfers
are permitted. The same finite complete routes own admission and the fixture roster.
"""

from typing import Final

from kamerton_python_shared.training.residency import (
    TrainingResidencyStatus,
    project_training_state_residency,
)

from .._registered_routes import REGISTERED_EXECUTION_ROUTES

SOURCE_TRAINING_RESIDENCY: Final[TrainingResidencyStatus] = "implemented"


def training_state_residency_rows() -> list[dict[str, object]]:
    """Emit exactly one source-property row per roster route in execution-digest order."""
    return project_training_state_residency(REGISTERED_EXECUTION_ROUTES, SOURCE_TRAINING_RESIDENCY)
