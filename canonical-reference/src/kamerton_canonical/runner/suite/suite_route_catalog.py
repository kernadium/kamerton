"""Retain the exact authenticated elementary-route catalog used by tolerance assets."""

from __future__ import annotations

from ...diagnostics.elementary_envelope import canonical_elementary_envelope_catalog
from ...diagnostics.elementary_envelope_codec import (
    decode_elementary_envelope_catalog,
    elementary_envelope_catalog_sha256,
    encode_elementary_envelope_catalog,
)
from ...diagnostics.tolerance_contract import ELEMENTARY_ENVELOPE_CATALOG_KIND
from ...errors import CanonicalReferenceError
from ..protocol.artifact_identity import ArtifactReference
from .suite_artifact_writer import JSON_MEDIA_TYPE, TOLERANCE_CONTRACT, SuiteObjectWriter


def authenticated_seed_catalog_payload() -> bytes:
    """Encode and authenticate the governed one-route elementary catalog snapshot."""

    catalog = canonical_elementary_envelope_catalog()
    payload = encode_elementary_envelope_catalog(catalog)
    digest = elementary_envelope_catalog_sha256(payload)
    decoded = decode_elementary_envelope_catalog(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=digest,
    )
    if decoded != catalog:
        raise CanonicalReferenceError("elementary envelope catalog round-trip changed its value")
    return payload


def add_seed_catalog(
    writer: SuiteObjectWriter,
    payload: bytes,
) -> ArtifactReference:
    """Retain one already-authenticated catalog before any dependent TOL object."""

    digest = elementary_envelope_catalog_sha256(payload)
    decode_elementary_envelope_catalog(
        payload,
        expected_byte_count=len(payload),
        expected_sha256=digest,
    )
    return writer.add(
        payload,
        role=ELEMENTARY_ENVELOPE_CATALOG_KIND,
        contract_id=TOLERANCE_CONTRACT,
        media_type=JSON_MEDIA_TYPE,
    )


__all__ = ["add_seed_catalog", "authenticated_seed_catalog_payload"]
