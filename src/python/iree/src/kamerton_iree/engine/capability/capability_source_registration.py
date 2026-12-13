"""Read the existing installed package-layout registration, never caller proposals."""

import json
from dataclasses import asdict
from typing import cast

from ...kernels.execution_target import HIP_TARGET, route_target
from .capability_public_identity import CapabilityEvidenceNotStartedError, CapabilityRouteIdentity
from .capability_registration import PROPOSED_PROVIDER_ROUTE_ID, ROUTE_PREDICATE_REGISTRATIONS


def installed_capability_route(
    layout_bytes: bytes, provider_route_id: str = PROPOSED_PROVIDER_ROUTE_ID
) -> CapabilityRouteIdentity:
    """Require one exact IREE package row, each route's seven predicate joins and named route."""
    document = json.loads(layout_bytes)
    if type(document) is not dict or type(document.get("engines")) is not list:
        raise ValueError("installed package layout has no engine denominator")
    rows = []
    for row in document["engines"]:
        if type(row) is not dict or type(row.get("package")) is not dict:
            raise ValueError("installed package layout has a malformed engine registration")
        if row["package"].get("import_package") == "kamerton_iree":
            rows.append(row)
    if not rows:
        raise CapabilityEvidenceNotStartedError(
            "python_iree public capability registration not_started"
        )
    if len(rows) != 1:
        raise ValueError("installed python_iree capability registration must be unique")
    row = rows[0]
    expected = [
        asdict(value)
        for registrations in ROUTE_PREDICATE_REGISTRATIONS.values()
        for value in registrations
    ]
    if (
        row.get("capability_predicate_registrations") != expected
        or row.get("target_identity_scheme") != HIP_TARGET.target_identity_scheme
    ):
        raise ValueError(
            "installed python_iree capability predicates/target scheme differ from their owners"
        )
    route = _installed_route(row, provider_route_id)
    identities = [route.get(name) for name in ("backend_id", "provider_id", "device_id")]
    if any(type(value) is not str for value in identities) or type(row.get("engine_id")) is not str:
        raise ValueError(
            "installed python_iree capability route identities must be registered strings"
        )
    backend, provider, device = cast(list[str], identities)
    return CapabilityRouteIdentity(cast(str, row["engine_id"]), backend, provider, device)


def _installed_route(row: dict[str, object], provider_route_id: str) -> dict[str, object]:
    """The named route among the row's listed routes (or the row's own route), implemented.

    Its registered scheme must be the one its own target publishes (PROTOCOL-001).
    """
    try:
        scheme = route_target(provider_route_id).target_identity_scheme
    except ValueError as error:
        raise CapabilityEvidenceNotStartedError(
            "python_iree public capability registration not_started for this route"
        ) from error
    listed = row.get("routes", [row])
    routes = [
        route
        for route in (listed if type(listed) is list else [])
        if type(route) is dict
        and ".".join(str(route.get(name)) for name in ("backend_id", "provider_id"))
        == provider_route_id.removeprefix(f"{row.get('engine_id')}.")
    ]
    if (
        len(routes) != 1
        or routes[0].get("target_identity_scheme") != scheme
        or routes[0].get("status", "implemented") != "implemented"
    ):
        raise CapabilityEvidenceNotStartedError(
            "python_iree public capability registration not_started for this route"
        )
    return cast(dict[str, object], routes[0])
