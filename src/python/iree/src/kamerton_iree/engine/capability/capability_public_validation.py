"""Rebuild the one python_iree capability projection before ordinary report-last publication."""

import json
from typing import Any

import rfc8785
from kamerton_python_shared.capability.answer import (
    require_canonical_evidence_document,
    require_matching_evidence_references,
)

from .capability_observation import RuntimeCapabilityObservation
from .capability_public_evidence import CapabilityEvidencePublication, encode_capability_evidence
from .capability_public_identity import CapabilityRouteIdentity
from .capability_publication import (
    CapabilityPublicationScope,
    CapturedCapabilityPublication,
    prepare_capability_publication,
)
from .capability_registration import ROUTE_PREDICATE_REGISTRATIONS


def _original_observation(document: dict[str, Any]) -> RuntimeCapabilityObservation:
    source = dict(document)
    source.pop("device_key")
    source.pop("predicate_values")
    source.pop("resident_forward_sequence", None)
    source.pop("missing_proof")
    source.pop("assessment_identity")
    payload = encode_capability_evidence(source)
    return RuntimeCapabilityObservation(payload, json.loads(payload)["assessment_identity"])


def validate_capability_publication(
    capture: CapturedCapabilityPublication,
    publication: CapabilityEvidencePublication,
    route: CapabilityRouteIdentity,
) -> None:
    """Authenticate every row, fact-slot, pointer, artifact identity and source route join."""
    if type(capture) is not CapturedCapabilityPublication:
        raise ValueError("capability collector returned a foreign publication")
    document = require_canonical_evidence_document(capture.payload, canonical_encode=rfc8785.dumps)
    result = require_canonical_evidence_document(
        capture.result_bytes, canonical_encode=rfc8785.dumps
    )
    device_key = document.get("device_key")
    if type(device_key) is not dict:
        raise ValueError("capability evidence device key differs from the expected route device")
    require_matching_evidence_references(
        result,
        capture.payload,
        canonical_encode=rfc8785.dumps,
        expected_device_key=device_key,
    )
    scope = CapabilityPublicationScope(
        ROUTE_PREDICATE_REGISTRATIONS[route.provider_route_id],
        result["selftest_fixture_roster_sha256"],
        tuple(result["training_state_residency"]),
        tuple(document["missing_proof"].items()),
        tuple(document.get("resident_forward_sequence", ())),
    )
    rebuilt = prepare_capability_publication(
        route, _original_observation(document), publication, document["predicate_values"], scope
    )
    if rebuilt.payload != capture.payload or rebuilt.result_bytes != capture.result_bytes:
        raise ValueError(
            "capability artifact/result physical-key, predicate or reference joins differ"
        )
