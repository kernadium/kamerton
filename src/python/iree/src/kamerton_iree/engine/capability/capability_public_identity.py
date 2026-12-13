"""Closed python_iree physical-key joins over the existing raw HAL observation owner."""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast

import rfc8785

from ...kernels.execution_target import IreeExecutionTarget, route_target
from .capability_observation import RuntimeCapabilityObservation, require_observation_producer
from .capability_registration import ROUTE_PREDICATE_REGISTRATIONS


class CapabilityEvidenceNotStartedError(RuntimeError):
    """Missing evidence is not a false hardware predicate or a public registration."""


@dataclass(frozen=True, slots=True)
class CapabilityRouteIdentity:
    """The source-selected registration key; HAL ordinals never supply these identities."""

    engine_id: str
    backend_id: str
    provider_id: str
    device_id: str

    def __post_init__(self) -> None:
        values = (self.engine_id, self.backend_id, self.provider_id, self.device_id)
        if any(
            type(value) is not str or not value or any(character.isspace() for character in value)
            for value in values
        ):
            raise ValueError("capability route identities require nonempty registered tokens")
        if ".".join(values[:3]) not in ROUTE_PREDICATE_REGISTRATIONS:
            raise ValueError("capability route is outside the existing python_iree owner proposal")

    @property
    def provider_route_id(self) -> str:
        return ".".join((self.engine_id, self.backend_id, self.provider_id))


def observation_document(observation: RuntimeCapabilityObservation) -> dict[str, object]:
    """Reverify canonical retained bytes and the existing assessment identity framing."""
    if type(observation) is not RuntimeCapabilityObservation:
        raise ValueError("capability publication requires the existing observation owner")
    document = json.loads(observation.canonical_bytes)
    if type(document) is not dict or rfc8785.dumps(document) != observation.canonical_bytes:
        raise ValueError("capability observation bytes must be canonical JSON")
    assessment = document.pop("assessment_identity", None)
    if (
        assessment != observation.assessment_identity
        or hashlib.sha256(rfc8785.dumps(document)).hexdigest() != assessment
    ):
        raise ValueError("capability observation assessment identity differs")
    document["assessment_identity"] = assessment
    return cast(dict[str, object], document)


def _require_selected_query(
    document: dict[str, object], source: dict[str, object], target: IreeExecutionTarget
) -> None:
    query = document.get("runtime_query")
    if type(query) is not dict:
        raise ValueError("physical key requires retained actual selected query evidence")
    query = cast(dict[str, object], query)
    record = query.get("selected_record")
    if type(record) is not dict:
        raise ValueError("physical key selected query record is missing")
    record = cast(dict[str, object], record)
    if (
        set(record) != {"path", "name", "device_id"}
        or record["path"] != source["path"]
        or record["name"] != source["name"]
        or type(record["device_id"]) not in (str, int)
        or str(record["device_id"]) != source["device_id"]
        or type(query.get("available_device_count")) is not int
        or query["available_device_count"] != 1
        or query.get("source") != target.query_source
        or query.get("selected_record_sha256")
        != hashlib.sha256(rfc8785.dumps(cast(dict[str, Any], record))).hexdigest()
    ):
        raise ValueError("physical key differs from exact same-context selected query evidence")


def physical_device_key(
    route: CapabilityRouteIdentity, observation: RuntimeCapabilityObservation
) -> dict[str, object]:
    """Use the exact observed raw tuple, never an ISA name, a gpu_1 ordinal or another scheme.

    The route's own target owns the driver and scheme its identity must carry, so one route's
    publication never accepts the other route's observation.
    """
    if type(route) is not CapabilityRouteIdentity:
        raise ValueError("capability physical key requires the exact route identity owner")
    target = route_target(route.provider_route_id)
    document = observation_document(observation)
    identity = document.get("target_identity")
    source = document.get("source_local_hal_identity")
    if type(identity) is not dict or type(source) is not dict:
        raise ValueError("capability physical identity observation is incomplete")
    source = cast(dict[str, object], source)
    if source.get("driver") != target.hal_driver:
        raise ValueError("capability observation driver differs from the route's own target")
    if any(
        not target.admits_record_field(field, source.get(field))
        for field in ("path", "name", "device_id")
    ):
        raise ValueError("capability physical query requires the exact nonempty raw record")
    expected = rfc8785.dumps([cast(str, source["path"]), cast(str, source["name"])]).decode()
    if identity != {"scheme": target.target_identity_scheme, "value": expected}:
        raise ValueError("capability physical tuple differs from the actual selected HAL record")
    require_observation_producer(document.get("producer_identity_sha256"))
    _require_selected_query(document, source, target)
    return {
        "engine_id": route.engine_id,
        "backend_id": route.backend_id,
        "provider_id": route.provider_id,
        "device_id": route.device_id,
        "target_identity": identity,
    }
