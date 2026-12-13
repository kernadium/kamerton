"""Closed python_iree capability projection; missing evidence never becomes a false predicate."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

import rfc8785
from kamerton_python_shared.capability.answer import CapabilityValue, predicate_answer_fields
from kamerton_python_shared.runner.capability_projection import DTYPE_DENOMINATOR_ID
from kamerton_python_shared.training.residency import project_repeatability

from .capability_observation import RuntimeCapabilityObservation, require_observation_producer
from .capability_public_evidence import (
    CapabilityEvidencePublication,
    encode_capability_evidence,
    evidence_reference,
    topology_fact_slots,
)
from .capability_public_identity import (
    CapabilityEvidenceNotStartedError,
    CapabilityRouteIdentity,
    observation_document,
    physical_device_key,
)
from .capability_registration import (
    DTYPE_DENOMINATOR,
    ROUTE_PREDICATE_REGISTRATIONS,
    PredicateRegistrationProposal,
)


@dataclass(frozen=True, slots=True)
class CapturedCapabilityPublication:
    """Output bytes and their five-field projection; not evidence acquisition or qualification."""

    payload: bytes
    result_bytes: bytes

    @property
    def result(self) -> dict[str, object]:
        """Return a fresh projection; retained canonical bytes cannot alias caller mutations."""
        return cast(dict[str, object], json.loads(self.result_bytes))


@dataclass(frozen=True, slots=True)
class CapabilityPublicationScope:
    """Build-owned denominators; this projection does not install their registration."""

    registrations: tuple[PredicateRegistrationProposal, ...]
    selftest_fixture_roster_sha256: str
    training_state_residency: tuple[dict[str, object], ...]
    missing_proof: tuple[tuple[str, str], ...] = ()
    # PROTOCOL-001 resident_forward_sequence rows; empty when this producer supplied none.
    resident_forward_sequence: tuple[dict[str, object], ...] = ()


def _predicate_values(
    registrations: tuple[PredicateRegistrationProposal, ...],
    values: Mapping[str, CapabilityValue | None],
    missing_proof: Mapping[str, str],
) -> dict[str, CapabilityValue]:
    if registrations not in ROUTE_PREDICATE_REGISTRATIONS.values():
        raise ValueError(
            "python_iree capability registrations differ from the exact seven owned proposals"
        )
    expected = {row.predicate_id for row in registrations}
    if set(values) != expected:
        raise ValueError(
            "python_iree capability predicate evidence has a foreign/missing denominator"
        )
    captured: dict[str, CapabilityValue] = {}
    unclaimed = {identity for identity, value in values.items() if value in (None, "not_claimed")}
    if set(missing_proof) != unclaimed:
        raise CapabilityEvidenceNotStartedError(
            "not_claimed answers require exact missing-proof names"
        )
    for row in registrations:
        value = values[row.predicate_id]
        if value is None or value == "not_claimed":
            predicate_answer_fields("not_claimed", None, missing_proof[row.predicate_id])
            captured[row.predicate_id] = "not_claimed"
        elif type(value) is bool:
            captured[row.predicate_id] = value
        else:
            raise ValueError(
                "python_iree capability values require observed booleans or not_claimed"
            )
    return captured


def prepare_capability_publication(
    route: CapabilityRouteIdentity,
    observation: RuntimeCapabilityObservation,
    publication: CapabilityEvidencePublication,
    predicate_values: Mapping[str, CapabilityValue | None],
    scope: CapabilityPublicationScope,
) -> CapturedCapabilityPublication:
    """Project completed existing inputs only; never run a probe, register or activate a route."""
    key = physical_device_key(route, observation)
    raw = observation_document(observation)
    if raw["producer_identity_sha256"] != publication.producer_identity_sha256:
        raise ValueError("capability observation/publication producer identities differ")
    require_observation_producer(scope.selftest_fixture_roster_sha256)
    registrations = scope.registrations
    missing_proof = dict(scope.missing_proof)
    if len(missing_proof) != len(scope.missing_proof):
        raise ValueError("capability missing-proof identities must be unique")
    if registrations != ROUTE_PREDICATE_REGISTRATIONS[route.provider_route_id]:
        raise ValueError("python_iree capability registrations belong to another route")
    values = _predicate_values(registrations, predicate_values, missing_proof)
    raw.pop("assessment_identity")
    raw.update(device_key=key, predicate_values=values, missing_proof=missing_proof)
    if scope.resident_forward_sequence:
        raw["resident_forward_sequence"] = list(scope.resident_forward_sequence)
    payload = encode_capability_evidence(raw)
    topology = topology_fact_slots(raw, payload, publication, key)
    predicates = [
        {
            **key,
            "predicate_id": row.predicate_id,
            **predicate_answer_fields(
                values[row.predicate_id],
                None
                if values[row.predicate_id] == "not_claimed"
                else evidence_reference(
                    payload, publication, key, f"/predicate_values/{row.predicate_id}", row
                ),
                missing_proof.get(row.predicate_id),
            ),
        }
        for row in sorted(registrations, key=lambda value: value.predicate_id)
    ]
    document: dict[str, object] = {
        "dtype_denominator_id": DTYPE_DENOMINATOR_ID,
        "device_rows": [_device_row(key, topology, values, registrations)],
        "predicate_rows": predicates,
        "selftest_fixture_roster_sha256": scope.selftest_fixture_roster_sha256,
        "training_state_residency": list(scope.training_state_residency),
        "repeatability": project_repeatability(list(scope.training_state_residency)),
    }
    if scope.resident_forward_sequence:
        document["resident_forward_sequence"] = list(scope.resident_forward_sequence)
    return CapturedCapabilityPublication(payload, rfc8785.dumps(cast(dict[str, Any], document)))


def _device_row(
    key: dict[str, object],
    topology: dict[str, object],
    values: dict[str, CapabilityValue],
    registrations: tuple[PredicateRegistrationProposal, ...],
) -> dict[str, object]:
    dtype_rows = [
        {
            "dtype": dtype,
            **{
                row.predicate_kind: values[row.predicate_id]
                for row in registrations
                if row.dtype == dtype
            },
        }
        for dtype in DTYPE_DENOMINATOR
    ]
    return {
        **key,
        "topology": topology,
        "dtype_capabilities": dtype_rows,
        "instruction_routes": [],
    }
