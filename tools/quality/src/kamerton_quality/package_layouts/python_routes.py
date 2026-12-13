"""Execution routes recorded by the Python package layout, in the Julia layout's route shape.

Each engine row names its primary route in its own ``backend_id``, ``provider_id``,
``device_id``, ``target_id`` and ``target_identity_scheme`` fields. A row without ``routes``
has exactly that one route, which is what every Python row meant before several routes per
engine were allowed. A row with several routes lists all of them under ``routes``, as the
Julia layout does: each listed route also records its ``provider_route_id``
(``<engine_id>.<backend_id>.<provider_id>``) and its ``status`` (``implemented`` or
``not_started``). The first listed route is the primary route: it must be implemented and
equal the row's own fields, so a reader of those fields keeps reading the same route. Every
capability predicate registration of the row names one recorded route.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import cast

from ..architecture_edges.architecture_edges_model import ArchitectureEdgeError

ROUTE_IDENTITY_FIELDS = (
    "backend_id",
    "provider_id",
    "device_id",
    "target_id",
    "target_identity_scheme",
)
ROUTE_STATUSES = frozenset({"implemented", "not_started"})
# The row's own vector mechanism describes its primary route, like the identity fields.
_PRIMARY_ROUTE_FIELDS = (*ROUTE_IDENTITY_FIELDS, "vector_instruction_mechanism")
_REQUIRED_LISTED_FIELDS = frozenset({*ROUTE_IDENTITY_FIELDS, "provider_route_id", "status"})
_OPTIONAL_LISTED_FIELDS = frozenset({"configuration_ids", "vector_instruction_mechanism"})


@dataclass(frozen=True, slots=True)
class PythonLayoutRoute:
    """One recorded route; the single route of a row without ``routes`` records no status."""

    engine_id: str
    backend_id: str
    provider_id: str
    device_id: str
    target_id: str
    target_identity_scheme: str
    status: str | None

    @property
    def provider_route_id(self) -> str:
        return f"{self.engine_id}.{self.backend_id}.{self.provider_id}"


def _text(record: Mapping[str, object], field: str, owner: str) -> str:
    value = record.get(field)
    if not isinstance(value, str) or not value:
        raise ArchitectureEdgeError(f"{owner} field {field} must be a nonempty string")
    return value


def _route(
    engine_id: str, record: Mapping[str, object], status: str | None, owner: str
) -> PythonLayoutRoute:
    return PythonLayoutRoute(
        engine_id=engine_id,
        backend_id=_text(record, "backend_id", owner),
        provider_id=_text(record, "provider_id", owner),
        device_id=_text(record, "device_id", owner),
        target_id=_text(record, "target_id", owner),
        target_identity_scheme=_text(record, "target_identity_scheme", owner),
        status=status,
    )


def _require_configuration_ids(value: object, owner: str) -> None:
    if (
        not isinstance(value, list)
        or any(not isinstance(identity, str) or not identity for identity in value)
        or len(set(value)) != len(value)
    ):
        raise ArchitectureEdgeError(f"{owner} configuration_ids must be unique nonempty strings")


def _listed_route(engine_id: str, value: object) -> PythonLayoutRoute:
    """Read one route listed under ``routes``; its field set is closed."""

    owner = f"Python layout route of {engine_id}"
    if not isinstance(value, Mapping):
        raise ArchitectureEdgeError(f"{owner} must be an object")
    record = cast(Mapping[str, object], value)
    unrecorded = sorted(set(record) - _REQUIRED_LISTED_FIELDS - _OPTIONAL_LISTED_FIELDS)
    if unrecorded:
        raise ArchitectureEdgeError(f"{owner} has unrecorded fields {unrecorded}")
    status = _text(record, "status", owner)
    if status not in ROUTE_STATUSES:
        raise ArchitectureEdgeError(
            f"{owner} status {status} is not one of {sorted(ROUTE_STATUSES)}"
        )
    route = _route(engine_id, record, status, owner)
    if _text(record, "provider_route_id", owner) != route.provider_route_id:
        raise ArchitectureEdgeError(f"{owner} provider_route_id must be {route.provider_route_id}")
    if "vector_instruction_mechanism" in record:
        _text(record, "vector_instruction_mechanism", owner)
    if "configuration_ids" in record:
        _require_configuration_ids(record["configuration_ids"], owner)
    return route


def _listed_routes(engine: Mapping[str, object], owner: str) -> tuple[PythonLayoutRoute, ...]:
    """Read ``routes``; the first listed route must be the row's own implemented route."""

    listed = engine["routes"]
    if not isinstance(listed, list) or not listed:
        raise ArchitectureEdgeError(f"{owner} routes must be a nonempty list")
    engine_id = cast(str, engine["engine_id"])
    routes = tuple(_listed_route(engine_id, value) for value in listed)
    identities = [route.provider_route_id for route in routes]
    if len(set(identities)) != len(identities):
        raise ArchitectureEdgeError(f"{owner} routes repeat a provider_route_id")
    first = cast(Mapping[str, object], listed[0])
    if any(first.get(field) != engine[field] for field in _PRIMARY_ROUTE_FIELDS if field in engine):
        raise ArchitectureEdgeError(f"{owner} own route fields must equal its first listed route")
    if routes[0].status != "implemented":
        raise ArchitectureEdgeError(f"{owner} first listed route must be implemented")
    return routes


def _require_recorded_predicate_routes(
    engine: Mapping[str, object], routes: tuple[PythonLayoutRoute, ...], owner: str
) -> None:
    registrations = engine.get("capability_predicate_registrations", [])
    if not isinstance(registrations, list):
        raise ArchitectureEdgeError(f"{owner} capability_predicate_registrations must be a list")
    recorded = {route.provider_route_id for route in routes}
    for registration in registrations:
        if not isinstance(registration, Mapping):
            raise ArchitectureEdgeError(f"{owner} capability predicate must be an object")
        record = cast(Mapping[str, object], registration)
        if _text(record, "provider_route_id", f"{owner} capability predicate") not in recorded:
            raise ArchitectureEdgeError(f"{owner} capability predicate names an unrecorded route")


def python_layout_routes(engine: Mapping[str, object]) -> tuple[PythonLayoutRoute, ...]:
    """Return one engine row's recorded routes, primary route first, or refuse the record."""

    engine_id = _text(engine, "engine_id", "Python layout engine")
    owner = f"Python layout engine {engine_id}"
    # The row's own fields are required in both forms: they always name the primary route.
    primary = _route(engine_id, engine, None, owner)
    routes = _listed_routes(engine, owner) if "routes" in engine else (primary,)
    _require_recorded_predicate_routes(engine, routes, owner)
    return routes


__all__ = [
    "ROUTE_IDENTITY_FIELDS",
    "ROUTE_STATUSES",
    "PythonLayoutRoute",
    "python_layout_routes",
]
