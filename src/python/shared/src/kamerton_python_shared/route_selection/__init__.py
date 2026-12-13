"""The one execution route an ordinary engine process serves.

An ordinary engine process serves one request, so it executes on one route. Admitting the
request's route, or the first engine operation on a configuration that names a route, selects
that route's choice (a JAX device class, an IREE execution target) before anything executes.
Selecting the same choice again changes nothing. A second, different choice is refused, as is a
choice outside the engine's routes and an execution that names none of them. Until a route is
selected the engine's default choice answers, so callers that select nothing (an isolated kernel
call has no configuration) keep the engine's existing default behaviour.

Each engine owns its route table, its choices and its selection; only this mechanism is shared.
"""

from collections.abc import Callable, Mapping
from typing import Protocol, final

# One route identity: engine_id, backend_id, provider_id, target_id and device_id, in that order.
type RouteIdentity = tuple[str, str, str, str, str]


class RouteNamingExecution(Protocol):
    """The route fields of a requested or configured execution."""

    @property
    def engine_id(self) -> str: ...

    @property
    def backend_id(self) -> str: ...

    @property
    def provider_id(self) -> str: ...

    @property
    def target_id(self) -> str: ...

    @property
    def device_id(self) -> str: ...


def route_identity(execution: RouteNamingExecution) -> RouteIdentity:
    """The five route fields of one execution, in the route tables' order."""
    return (
        execution.engine_id,
        execution.backend_id,
        execution.provider_id,
        execution.target_id,
        execution.device_id,
    )


@final
class OneRequestRouteSelection[Choice]:
    """One process's selected route choice; ``current`` stays None until a route is selected."""

    __slots__ = ("_before_first_selection", "_default", "_label", "_routes", "current")

    def __init__(
        self,
        label: str,
        routes: Mapping[RouteIdentity, Choice],
        default: Choice,
        before_first_selection: Callable[[Choice], None] | None = None,
    ) -> None:
        # Refusal word for the choice, as in "JAX execution device".
        self._label = label
        self._routes = dict(routes)
        self._default = default
        # Runs once, before the first choice is recorded (JAX limits its platforms there).
        self._before_first_selection = before_first_selection
        self.current: Choice | None = None

    def select(self, choice: Choice) -> None:
        """Select one of the engine's route choices for this process."""
        if not any(choice is known for known in self._routes.values()):
            raise ValueError(f"{self._label} is not one of the engine's route choices")
        if self.current is not None and self.current is not choice:
            raise ValueError(f"this process already selected another route's {self._label}")
        if self.current is None and self._before_first_selection is not None:
            self._before_first_selection(choice)
        self.current = choice

    def select_route_of(self, execution: RouteNamingExecution) -> Choice:
        """Select the choice of the route an execution names; any other execution is refused."""
        choice = self._routes.get(route_identity(execution))
        if choice is None:
            raise ValueError(f"the execution names no route of this engine; no {self._label}")
        self.select(choice)
        return choice

    def selected(self) -> Choice:
        """The selected choice, or the engine's default until a route is selected."""
        return self._default if self.current is None else self.current


__all__ = [
    "OneRequestRouteSelection",
    "RouteIdentity",
    "RouteNamingExecution",
    "route_identity",
]
