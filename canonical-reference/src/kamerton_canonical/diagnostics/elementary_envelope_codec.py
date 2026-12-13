"""Strict RFC-8785 codec for authenticated elementary-envelope catalogs."""

import re

from ..configuration.json_fields import (
    require_array,
    require_closed_fields,
    require_nonempty_string,
    require_nonnegative_finite,
)
from ..errors import CanonicalReferenceError
from .elementary_envelope import (
    AdmittedElementaryRoute,
    AdmittedFunctionEnvelope,
    ElementaryEnvelopeCatalog,
    ElementaryEvaluationDtype,
    ElementaryFunctionFamily,
    EnvelopeReviewEvidence,
    validate_elementary_envelope_catalog,
)
from .tolerance_contract import (
    ELEMENTARY_ENVELOPE_CATALOG_KIND,
    ToleranceJsonCodecSpec,
    canonical_tolerance_bytes,
    decode_canonical_tolerance_json,
    tolerance_payload_sha256,
    unwrap_tolerance_payload,
    wrap_tolerance_payload,
)

_SHA256 = re.compile(r"[0-9a-f]{64}\Z", flags=re.ASCII)
_CATALOG_JSON_SPEC = ToleranceJsonCodecSpec(
    role="elementary envelope catalog",
    payload_role="elementary envelope catalog payload",
    utf8_role="elementary envelope catalog",
    field_role="elementary envelope",
    bytes_role="elementary envelope",
    invalid_json_message="elementary envelope catalog must be valid JSON",
)


def _evidence_json(evidence: EnvelopeReviewEvidence) -> dict[str, object]:
    return {
        "evidence_id": evidence.evidence_id,
        "evidence_sha256": evidence.evidence_sha256,
    }


def _envelope_json(envelope: AdmittedFunctionEnvelope) -> dict[str, object]:
    return {
        "evaluation_dtype": envelope.evaluation_dtype,
        "function_family": envelope.function_family,
        "maximum_error_ulps": envelope.maximum_error_ulps,
    }


def _route_json(route: AdmittedElementaryRoute) -> dict[str, object]:
    return {
        "catalog_route_id": route.catalog_route_id,
        "function_envelopes": [_envelope_json(item) for item in route.function_envelopes],
        "implementation_identity": route.implementation_identity,
        "review_evidence": [_evidence_json(item) for item in route.review_evidence],
    }


def elementary_envelope_catalog_to_json(
    catalog: ElementaryEnvelopeCatalog,
) -> dict[str, object]:
    """Map one validated catalog to the shared tolerance wrapper."""

    validate_elementary_envelope_catalog(catalog)
    payload: dict[str, object] = {
        "asset_version": catalog.asset_version,
        "catalog_series_id": catalog.catalog_series_id,
        "predecessor_catalog_sha256": catalog.predecessor_catalog_sha256,
        "routes": [_route_json(route) for route in catalog.routes],
        "tolerance_decision_id": catalog.tolerance_decision_id,
    }
    return wrap_tolerance_payload(ELEMENTARY_ENVELOPE_CATALOG_KIND, payload)


def _canonical_bytes(value: object) -> bytes:
    return canonical_tolerance_bytes(value, role="elementary envelope catalog")


def encode_elementary_envelope_catalog(catalog: ElementaryEnvelopeCatalog) -> bytes:
    """Encode one catalog as canonical JSON without a trailing newline."""

    return _canonical_bytes(elementary_envelope_catalog_to_json(catalog))


def elementary_envelope_catalog_sha256(payload: bytes) -> str:
    """Return the lowercase SHA-256 of exact catalog bytes."""

    return tolerance_payload_sha256(payload, payload_role="elementary envelope catalog payload")


def _optional_sha256(value: object) -> str | None:
    if value is None:
        return None
    if type(value) is not str or _SHA256.fullmatch(value) is None:
        raise CanonicalReferenceError("predecessor catalog must be lowercase SHA-256 or null")
    return value


def _family(value: object) -> ElementaryFunctionFamily:
    if value not in ("division", "exp", "log", "reciprocal", "sqrt"):
        raise CanonicalReferenceError("function envelope family is unsupported")
    return value


def _dtype(value: object) -> ElementaryEvaluationDtype:
    if value not in ("binary32", "binary64"):
        raise CanonicalReferenceError("function envelope evaluation dtype is unsupported")
    return value


def _evidence(value: object) -> EnvelopeReviewEvidence:
    document = require_closed_fields(value, EnvelopeReviewEvidence, "envelope review evidence")
    return EnvelopeReviewEvidence(
        evidence_id=require_nonempty_string(document["evidence_id"], "envelope review evidence ID"),
        evidence_sha256=require_nonempty_string(
            document["evidence_sha256"], "envelope review evidence digest"
        ),
    )


def _envelope(value: object) -> AdmittedFunctionEnvelope:
    document = require_closed_fields(value, AdmittedFunctionEnvelope, "function envelope")
    return AdmittedFunctionEnvelope(
        function_family=_family(document["function_family"]),
        evaluation_dtype=_dtype(document["evaluation_dtype"]),
        maximum_error_ulps=require_nonnegative_finite(
            document["maximum_error_ulps"], "function maximum error ULPs"
        ),
    )


def _route(value: object) -> AdmittedElementaryRoute:
    document = require_closed_fields(value, AdmittedElementaryRoute, "admitted elementary route")
    return AdmittedElementaryRoute(
        catalog_route_id=require_nonempty_string(document["catalog_route_id"], "catalog route ID"),
        implementation_identity=require_nonempty_string(
            document["implementation_identity"], "route implementation identity"
        ),
        function_envelopes=tuple(
            _envelope(item)
            for item in require_array(document["function_envelopes"], "route function envelopes")
        ),
        review_evidence=tuple(
            _evidence(item)
            for item in require_array(document["review_evidence"], "route review evidence")
        ),
    )


def elementary_envelope_catalog_from_json(value: object) -> ElementaryEnvelopeCatalog:
    """Reconstruct and validate one closed catalog wrapper."""

    document = require_closed_fields(
        unwrap_tolerance_payload(value, ELEMENTARY_ENVELOPE_CATALOG_KIND),
        ElementaryEnvelopeCatalog,
        "elementary envelope catalog",
    )
    catalog = ElementaryEnvelopeCatalog(
        asset_version=require_nonempty_string(document["asset_version"], "catalog asset version"),
        catalog_series_id=require_nonempty_string(
            document["catalog_series_id"], "catalog series ID"
        ),
        tolerance_decision_id=require_nonempty_string(
            document["tolerance_decision_id"], "decision ID"
        ),
        predecessor_catalog_sha256=_optional_sha256(document["predecessor_catalog_sha256"]),
        routes=tuple(
            _route(item) for item in require_array(document["routes"], "elementary envelope routes")
        ),
    )
    validate_elementary_envelope_catalog(catalog)
    return catalog


def decode_elementary_envelope_catalog(
    payload: bytes,
    *,
    expected_byte_count: int,
    expected_sha256: str,
) -> ElementaryEnvelopeCatalog:
    """Authenticate, strictly decode, and canonical-roundtrip one catalog."""

    decoded = decode_canonical_tolerance_json(
        payload,
        expected_byte_count,
        expected_sha256,
        _CATALOG_JSON_SPEC,
    )
    return elementary_envelope_catalog_from_json(decoded)


__all__ = [
    "decode_elementary_envelope_catalog",
    "elementary_envelope_catalog_from_json",
    "elementary_envelope_catalog_sha256",
    "elementary_envelope_catalog_to_json",
    "encode_elementary_envelope_catalog",
]
