"""Strict JSON codecs for authenticated provisional case and suite manifests."""

from __future__ import annotations

import hashlib
from typing import Final, cast

from ...data_type import NumericMode
from ...errors import CanonicalReferenceError
from ..protocol._manifest_wire import _authenticated_document, _canonical_bytes
from ..protocol.artifact_identity import (
    CASE_MANIFEST_CONTRACT,
    SUITE_MANIFEST_CONTRACT,
    ArtifactProvenance,
    ArtifactReference,
    CaseManifest,
    GenerationIdentity,
    GoldenStatus,
    SuiteCaseReference,
    SuiteDiagnosticReference,
    SuiteManifest,
    artifact_reference_from_document,
    closed_identity_document,
    decode_case_manifest,
    generation_identity_from_document,
)

__all__ = [
    "decode_case_manifest",
    "decode_suite_manifest",
    "encode_case_manifest",
    "encode_suite_manifest",
    "manifest_sha256",
]

_SUITE_FIELDS: Final = frozenset(
    {
        "cases",
        "contract_id",
        "diagnostics",
        "generation_identity",
        "golden_status",
        "outputs",
        "suite_id",
    }
)
_CASE_REFERENCE_FIELDS: Final = frozenset({"manifest", "numeric_mode", "roster_id"})
_DIAGNOSTIC_REFERENCE_FIELDS: Final = frozenset({"manifest", "roster_id"})


def _provenance_document(value: ArtifactProvenance) -> dict[str, object]:
    return {
        "input_sha256": list(value.input_sha256),
        "producer_id": value.producer_id,
        "input_files": list(value.input_files),
    }


def _artifact_document(value: ArtifactReference) -> dict[str, object]:
    return {
        "byte_count": value.byte_count,
        "contract_id": value.contract_id,
        "media_type": value.media_type,
        "path": value.path,
        "provenance": _provenance_document(value.provenance),
        "role": value.role,
        "sha256": value.sha256,
    }


def generation_identity_document(value: GenerationIdentity) -> dict[str, object]:
    """Render the single current generation projection used by manifests and lineage hashes."""
    return {
        "canonical_numerics_id": value.canonical_numerics_id,
        "generator_id": value.generator_id,
        "input_files": list(value.input_files),
        **value.consumed_versions.document(),
    }


def encode_case_manifest(value: CaseManifest) -> bytes:
    """Encode one closed case manifest as RFC 8785 bytes."""

    if type(value) is not CaseManifest:
        raise CanonicalReferenceError("case manifest must use its exact type")
    return _canonical_bytes(
        {
            "artifact_set_kind": value.artifact_set_kind,
            "artifacts": [_artifact_document(reference) for reference in value.artifacts],
            "case_id": value.case_id,
            "comparison_sites": list(value.comparison_sites),
            "contract_id": CASE_MANIFEST_CONTRACT,
            "generation_identity": generation_identity_document(value.generation_identity),
            "golden_status": value.golden_status,
            "numeric_mode": value.numeric_mode,
            "roster_id": value.roster_id,
            "variant_id": value.variant_id,
        }
    )


def encode_suite_manifest(value: SuiteManifest) -> bytes:
    """Encode one closed suite manifest as RFC 8785 bytes."""

    if type(value) is not SuiteManifest:
        raise CanonicalReferenceError("suite manifest must use its exact type")
    return _canonical_bytes(
        {
            "cases": [
                {
                    "manifest": _artifact_document(case.manifest),
                    "numeric_mode": case.numeric_mode,
                    "roster_id": case.roster_id,
                }
                for case in value.cases
            ],
            "contract_id": SUITE_MANIFEST_CONTRACT,
            "diagnostics": [
                {
                    "manifest": _artifact_document(diagnostic.manifest),
                    "roster_id": diagnostic.roster_id,
                }
                for diagnostic in value.diagnostics
            ],
            "generation_identity": generation_identity_document(value.generation_identity),
            "golden_status": value.golden_status,
            "outputs": [_artifact_document(reference) for reference in value.outputs],
            "suite_id": value.suite_id,
        }
    )


def decode_suite_manifest(
    payload: bytes, *, expected_byte_count: int, expected_sha256: str
) -> SuiteManifest:
    """Authenticate and decode exactly the current suite-manifest version."""

    document = closed_identity_document(
        _authenticated_document(
            payload,
            expected_byte_count=expected_byte_count,
            expected_sha256=expected_sha256,
        ),
        _SUITE_FIELDS,
        "suite manifest",
    )
    if document["contract_id"] != SUITE_MANIFEST_CONTRACT:
        raise CanonicalReferenceError("suite manifest contract identity is unsupported")
    raw_cases = document["cases"]
    raw_diagnostics = document["diagnostics"]
    raw_outputs = document["outputs"]
    if (
        type(raw_cases) is not list
        or type(raw_diagnostics) is not list
        or type(raw_outputs) is not list
    ):
        raise CanonicalReferenceError("suite cases, diagnostics, and outputs must be arrays")
    cases: list[SuiteCaseReference] = []
    for raw_case in raw_cases:
        case = closed_identity_document(raw_case, _CASE_REFERENCE_FIELDS, "suite case reference")
        cases.append(
            SuiteCaseReference(
                roster_id=cast(str, case["roster_id"]),
                numeric_mode=cast(NumericMode, case["numeric_mode"]),
                manifest=artifact_reference_from_document(case["manifest"]),
            )
        )
    diagnostics: list[SuiteDiagnosticReference] = []
    for raw_diagnostic in raw_diagnostics:
        diagnostic = closed_identity_document(
            raw_diagnostic,
            _DIAGNOSTIC_REFERENCE_FIELDS,
            "suite diagnostic reference",
        )
        diagnostics.append(
            SuiteDiagnosticReference(
                roster_id=cast(str, diagnostic["roster_id"]),
                manifest=artifact_reference_from_document(diagnostic["manifest"]),
            )
        )
    return SuiteManifest(
        suite_id=cast(str, document["suite_id"]),
        golden_status=cast(GoldenStatus, document["golden_status"]),
        generation_identity=generation_identity_from_document(document["generation_identity"]),
        cases=tuple(cases),
        diagnostics=tuple(diagnostics),
        outputs=tuple(artifact_reference_from_document(value) for value in raw_outputs),
    )


def manifest_sha256(payload: bytes) -> str:
    """Return one exact manifest byte identity."""

    if type(payload) is not bytes:
        raise CanonicalReferenceError("manifest payload must be exact bytes")
    return hashlib.sha256(payload).hexdigest()
