"""Public wire projection of retained, engine-owned device observations."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import rfc8785
from kamerton_python_shared.capability.answer import (
    CapabilityEvidenceDescriptor,
    CapabilityPredicateBinding,
    CapabilityValue,
    compile_target_evidence_reference,
    predicate_answer_fields,
    runtime_query_evidence_reference,
)
from kamerton_python_shared.capability.payloads import CapturedCapabilityEvidence
from kamerton_python_shared.route_selection import RouteIdentity
from kamerton_python_shared.training.residency import project_repeatability

_KINDS = ("library_accelerated", "native_matrix_core_on_this_device", "type_present")
_DTYPES = ("bf16", "fp32")
DTYPE_DENOMINATOR_ID: Final[str] = "kamerton:engine_protocol:1.0"


@dataclass(frozen=True, slots=True, kw_only=True)
class PublicCapabilityCapture:
    """Canonical capability JSON, public projection, and checksum-named sidecar payloads."""

    evidence: bytes
    capabilities: dict[str, object]
    payloads: Mapping[str, bytes]


def project_public_capabilities(
    captured: CapturedCapabilityEvidence,
    route: RouteIdentity,
    evidence_path: str,
    producer_argv: tuple[str, ...],
) -> PublicCapabilityCapture:
    """Bind an engine's own observation bytes to its selected route and output path."""
    document = json.loads(captured.document_bytes)
    key: dict[str, object] = dict(
        zip(("engine_id", "backend_id", "provider_id"), route[:3], strict=True)
    )
    key.update(device_id=route[4], target_identity=document["observations"]["target_identity"])
    route_id = ".".join(route[:3])
    values, missing = _answers(document, route_id)
    slots = _topology_slots(document)
    document.update(
        device_key=key, predicate_values=values, missing_proof=missing, topology_slots=slots
    )
    document["assessment_identity"] = hashlib.sha256(rfc8785.dumps(document)).hexdigest()
    payload = rfc8785.dumps(document)
    reference = _Reference(payload, document, evidence_path, producer_argv)
    predicates = [
        {
            **key,
            "predicate_id": identity,
            **predicate_answer_fields(
                value,
                None
                if value == "not_claimed"
                else reference(
                    f"/predicate_values/{identity}",
                    predicate_id=identity if identity.endswith(".library_accelerated") else None,
                ),
                missing.get(identity),
            ),
        }
        for identity, value in sorted(values.items())
    ]
    topology = _topology_projection(slots, reference)
    result: dict[str, object] = {
        "dtype_denominator_id": DTYPE_DENOMINATOR_ID,
        "device_rows": [
            {
                **key,
                "topology": topology,
                "dtype_capabilities": [
                    {
                        "dtype": dtype,
                        **{kind: values[f"{route_id}.{dtype}.{kind}"] for kind in _KINDS},
                    }
                    for dtype in _DTYPES
                ],
                "instruction_routes": [],
            }
        ],
        "predicate_rows": predicates,
        "selftest_fixture_roster_sha256": document["prepared_build_roster"]["sha256"],
        "training_state_residency": document["prepared_training_state_residency"],
        "repeatability": project_repeatability(document["prepared_training_state_residency"]),
        "resident_forward_sequence": document["resident_forward_sequence"],
    }
    return PublicCapabilityCapture(
        evidence=payload, capabilities=result, payloads=captured.payloads
    )


def _answers(
    document: dict[str, Any], route_id: str
) -> tuple[dict[str, CapabilityValue], dict[str, str]]:
    observed = document["observations"]["dtype_observations"]
    libraries = document["library_observations"]
    if [row["dtype"] for row in observed] != list(_DTYPES) or [
        row["dtype"] for row in libraries
    ] != list(_DTYPES):
        raise ValueError(
            "capability observations differ from the complete required dtype denominator"
        )
    values: dict[str, CapabilityValue] = {f"{route_id}.target_identity_observed": True}
    missing: dict[str, str] = {}
    for dtype, observation, library in zip(_DTYPES, observed, libraries, strict=True):
        identity = f"{route_id}.{dtype}.type_present"
        if "missing_proof" in observation:
            values[identity] = "not_claimed"
            missing[identity] = observation["missing_proof"]
        else:
            passed = observation.get("storage_witness_passed")
            if passed is None:
                values[identity] = "not_claimed"
                missing[identity] = f"{dtype}: executed storage witness verdict was not retained"
            elif type(passed) is not bool:
                raise ValueError("executed storage witness verdict must be boolean")
            else:
                values[identity] = passed
        identity = f"{route_id}.{dtype}.library_accelerated"
        if "missing_proof" in library:
            values[identity] = "not_claimed"
            missing[identity] = library["missing_proof"]
        else:
            if type(library["library_accelerated"]) is not bool:
                raise ValueError("executed shape-scoped library observation must be boolean")
            values[identity] = library["library_accelerated"]
        identity = f"{route_id}.{dtype}.native_matrix_core_on_this_device"
        values[identity] = "not_claimed"
        missing[identity] = (
            f"{dtype}: complete same-device instruction route and native tile proof not joined"
        )
    return values, missing


def _topology_slots(document: dict[str, Any]) -> dict[str, dict[str, object]]:
    return {
        row["fact_id"]: {"slot_state": "reported", "value": row["value"]}
        if row["query_result"] == "reported"
        else {"slot_state": "not_exposed", "reason_code": row["reason_code"]}
        for row in document["topology_queries"]
    }


class _Reference:
    def __init__(
        self, payload: bytes, document: dict[str, Any], path: str, argv: tuple[str, ...]
    ) -> None:
        self.document = document
        self.artifact = CapabilityEvidenceDescriptor.for_payload(
            path=path,
            payload=payload,
            producer_argv=argv,
            producer_identity_sha256=document["producer_identity_sha256"],
        )

    def __call__(self, pointer: str, *, predicate_id: str | None = None) -> dict[str, object]:
        if predicate_id is None:
            return runtime_query_evidence_reference(
                artifact=self.artifact,
                pointer=pointer,
                query_id=self.document["assessment_identity"],
                executed_device_identity=self.document["device_key"],
            )
        return compile_target_evidence_reference(
            artifact=self.artifact,
            pointer=pointer,
            target_identity=self.document["device_key"]["target_identity"],
            predicate=CapabilityPredicateBinding(
                predicate_id=predicate_id,
                predicate_value=self.document["predicate_values"][predicate_id],
            ),
        )


def _topology_projection(
    slots: dict[str, dict[str, object]], reference: _Reference
) -> dict[str, object]:
    projected: dict[str, dict[str, object]] = {}
    for name, slot in slots.items():
        reported = slot["slot_state"] == "reported"
        projected[name] = {
            **slot,
            "provenance" if reported else "non_exposure_evidence": reference(
                f"/topology_slots/{name}" + ("/value" if reported else "")
            ),
        }
    return {
        **{
            name: projected[name]
            for name in ("compute_unit_count", "wave_width", "shared_memory_size")
        },
        "cache_hierarchy": {
            level: {
                field: projected[f"cache_hierarchy.{level}.{field}"]
                for field in ("capacity", "line_size")
            }
            for level in ("l1", "l2", "llc")
        },
    }
