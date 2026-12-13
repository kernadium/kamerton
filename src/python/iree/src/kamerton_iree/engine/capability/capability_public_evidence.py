"""Existing PROTOCOL-001 evidence references and finite HAL fact-slot joins for python_iree."""

import hashlib
from dataclasses import dataclass
from typing import Any, cast

import rfc8785
from kamerton_python_shared.capability.answer import (
    CapabilityEvidenceDescriptor,
    CapabilityPredicateBinding,
    compile_target_evidence_reference,
    require_canonical_evidence_document,
    runtime_query_evidence_reference,
)

from .capability_observation import require_observation_producer
from .capability_registration import PredicateRegistrationProposal


@dataclass(frozen=True, slots=True)
class CapabilityEvidencePublication:
    """A create-once artifact declaration, not authority to run or advertise a device."""

    path: str
    producer_argv: tuple[str, ...]
    producer_identity_sha256: str

    def __post_init__(self) -> None:
        if (
            type(self.path) is not str
            or not self.path
            or self.path.startswith("/")
            or any(character in self.path for character in ("\\", ":", "\x00"))
            or any(part in ("", ".", "..") for part in self.path.split("/"))
        ):
            raise ValueError("capability evidence path must be canonical output-relative")
        if (
            type(self.producer_argv) is not tuple
            or not self.producer_argv
            or any(
                type(value) is not str or not value or "\x00" in value
                for value in self.producer_argv
            )
        ):
            raise ValueError("capability evidence producer requires shell-free argv")
        require_observation_producer(self.producer_identity_sha256)


def evidence_reference(
    payload: bytes,
    publication: CapabilityEvidencePublication,
    device_key: dict[str, object],
    pointer: str,
    registration: PredicateRegistrationProposal | None = None,
) -> dict[str, object]:
    """Bind byte identity separately from query identity, preserving class-specific fields."""
    document = require_canonical_evidence_document(payload, canonical_encode=rfc8785.dumps)
    if "device_key" in document and document["device_key"] != device_key:
        raise ValueError("capability evidence device key differs from the expected route device")
    artifact = CapabilityEvidenceDescriptor.for_payload(
        path=publication.path,
        payload=payload,
        producer_argv=publication.producer_argv,
        producer_identity_sha256=publication.producer_identity_sha256,
    )
    if registration is not None and registration.evaluation_classification == "compile_target":
        return compile_target_evidence_reference(
            artifact=artifact,
            pointer=pointer,
            target_identity=device_key["target_identity"],
            predicate=CapabilityPredicateBinding(
                predicate_id=registration.predicate_id,
                predicate_value=document["predicate_values"][registration.predicate_id],
            ),
        )
    return runtime_query_evidence_reference(
        artifact=artifact,
        pointer=pointer,
        query_id=document["assessment_identity"],
        executed_device_identity=device_key,
    )


def topology_fact_slots(
    document: dict[str, object],
    payload: bytes,
    publication: CapabilityEvidencePublication,
    device_key: dict[str, object],
) -> dict[str, object]:
    """Resolve all nine non-exposure results; no absent hardware values become null/false."""
    results = document.get("topology_non_exposure_results")
    names = (
        "compute_unit_count",
        "wave_width",
        "shared_memory_size",
        *(
            f"cache_hierarchy.{level}.{field}"
            for level in ("l1", "l2", "llc")
            for field in ("capacity", "line_size")
        ),
    )
    if type(results) is not dict or set(results) != set(names):
        raise ValueError("capability topology requires exactly the observed nine fact slots")
    results = cast(dict[str, object], results)
    slots: dict[str, object] = {}
    for name in names:
        result = results[name]
        if result != {
            "slot_state": "not_exposed",
            "reason_code": "iree_hal_device_enumeration_topology_not_exposed",
        }:
            raise ValueError(
                "capability fact slot differs from the owned query non-exposure result"
            )
        slots[name] = {
            **cast(dict[str, object], result),
            "non_exposure_evidence": evidence_reference(
                payload, publication, device_key, f"/topology_non_exposure_results/{name}"
            ),
        }
    return {
        **{
            name: slots[name] for name in ("compute_unit_count", "wave_width", "shared_memory_size")
        },
        "cache_hierarchy": {
            level: {
                field: slots[f"cache_hierarchy.{level}.{field}"]
                for field in ("capacity", "line_size")
            }
            for level in ("l1", "l2", "llc")
        },
    }


def encode_capability_evidence(document: dict[str, object]) -> bytes:
    """Retain one assessment identity over the complete existing evidence object."""
    if "assessment_identity" in document:
        raise ValueError("new capability evidence cannot borrow an old assessment identity")
    raw = rfc8785.dumps(cast(dict[str, Any], document))
    return rfc8785.dumps(
        cast(
            dict[str, Any],
            {
                **document,
                "assessment_identity": hashlib.sha256(raw).hexdigest(),
            },
        )
    )
