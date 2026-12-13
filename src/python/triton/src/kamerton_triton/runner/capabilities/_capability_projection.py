"""PROTOCOL-001 capabilities projection of one authenticated Triton engine capability snapshot.

The engine owns every observed value and its runtime-query binding into the canonical evidence
artifact; this runner module only adds the published path, argv and producer identity, and
refuses to project a result whose advertised rows and predicate rows disagree. The projection
emits the PROTOCOL-001 five-field envelope, including the build-owned declared
fixture roster identity and typed source-owned training residency property.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Final, cast

import rfc8785
from kamerton_canonical.runner.protocol.request_records import RequestArtifactReference
from kamerton_python_shared.capability.answer import (
    CapabilityEvidenceDescriptor,
    CapabilityEvidenceExpectation,
    CapabilityValue,
    predicate_answer_fields,
    require_canonical_evidence_document,
    runtime_query_evidence_reference,
    validate_predicate_answer,
)
from kamerton_python_shared.runner.capability_projection import DTYPE_DENOMINATOR_ID
from kamerton_python_shared.training.residency import project_repeatability

from kamerton_triton.data_type import ElementDataType
from kamerton_triton.engine.capability.capabilities import (
    NATIVE_MATRIX_NOT_SUPPORTED,
    EngineCapabilitySnapshot,
    NativeMatrixTileShape,
    dtype_predicate_id,
    provider_predicate_id,
)
from kamerton_triton.engine.capability.capability_identity import (
    CapabilityDeviceIdentity,
    RuntimeQueryBinding,
)
from kamerton_triton.engine.capability.capability_probe import CAPABILITY_DTYPE_DENOMINATOR
from kamerton_triton.engine.capability.capability_topology import (
    CacheCapacity,
    CacheLevel,
    CapabilityFactSlot,
    CapabilityFactState,
)

from .._selftest_roster import build_selftest_roster_sha256
from ._training_residency import training_state_residency_rows

type JsonObject = dict[str, object]

TARGET_IDENTITY_PREDICATE_ID: Final = provider_predicate_id("target_identity_observed")
TARGET_IDENTITY_NOT_OBSERVED: Final = "target_identity_not_observed"
# Contract: one registration per route predicate; the value is its registration-owned false
# reason. Provider-wide kinds, then the three dtype kinds for every denominator dtype.
PREDICATE_FALSE_REASONS: Final[Mapping[str, str]] = {
    provider_predicate_id("software_managed_shared_memory_route_present"): (
        "software_managed_shared_memory_route_not_supported"
    ),
    TARGET_IDENTITY_PREDICATE_ID: TARGET_IDENTITY_NOT_OBSERVED,
    provider_predicate_id("vector_instruction_route_present"): (
        "vector_instruction_route_not_supported"
    ),
    **{
        dtype_predicate_id(dtype, kind): reason
        for dtype in CAPABILITY_DTYPE_DENOMINATOR
        for kind, reason in (
            ("type_present", "dtype_not_present"),
            ("library_accelerated", "library_acceleration_not_supported"),
            ("native_matrix_core_on_this_device", NATIVE_MATRIX_NOT_SUPPORTED),
        )
    },
}
_DTYPE_FIELDS: Final = ("type_present", "library_accelerated", "native_matrix_core_on_this_device")
_LEVEL_SLOTS: Final = ("capacity", "line_size")


class CapabilityProjectionError(ValueError):
    """Refuse to publish a capabilities result whose joins do not hold."""


def verify_resident_forward_advertisement(document: JsonObject, observed: bytes) -> None:
    """The executed owner predicate, not an affirmative source flag, owns these rows."""
    evidence = json.loads(observed)
    if (
        type(evidence) is not dict
        or "resident_forward_sequence" not in evidence
        or document.get("resident_forward_sequence") != evidence["resident_forward_sequence"]
    ):
        raise CapabilityProjectionError(
            "resident forward advertisement differs from its executed probe"
        )


@dataclass(frozen=True, slots=True)
class EvidencePublication:
    """The published evidence artifact identity and the producer that wrote it."""

    artifact: RequestArtifactReference
    producer_argv: tuple[str, ...]
    producer_identity_sha256: str


def device_key(identity: CapabilityDeviceIdentity) -> JsonObject:
    """Return the exact closed five-field PROTOCOL-001 device key."""

    return {
        "engine_id": identity.engine_id,
        "backend_id": identity.backend_id,
        "provider_id": identity.provider_id,
        "device_id": identity.device_id,
        "target_identity": {
            "scheme": identity.target_identity.scheme,
            "value": identity.target_identity.value,
        },
    }


def capabilities_document(
    snapshot: EngineCapabilitySnapshot, publication: EvidencePublication
) -> JsonObject:
    """Project the snapshot into the protocol result and verify its advertisement joins."""

    evidence = _EvidenceFactory(publication, snapshot)
    key = device_key(snapshot.device_identity)
    device_row = {
        **key,
        "topology": _topology(snapshot, evidence),
        "dtype_capabilities": [
            {"dtype": row.dtype.identifier}
            | {field: getattr(row, field) for field in _DTYPE_FIELDS}
            for row in snapshot.dtype_capabilities
        ],
        "instruction_routes": [
            {
                "dtype": route.dtype.identifier,
                "instruction_mechanism": route.instruction_mechanism,
                "mechanism_kind": route.mechanism_kind.value,
                "claimed": route.claimed,
                "native_matrix_tile_shapes": _slot(
                    route.native_matrix_tile_shapes, _tiles, evidence
                ),
            }
            for route in snapshot.instruction_routes
        ],
    }
    predicate_rows = [
        {
            **key,
            "predicate_id": predicate_id,
            **predicate_answer_fields(
                value, None if binding is None else evidence(binding), missing
            ),
        }
        for predicate_id, (value, binding, missing) in sorted(_predicate_values(snapshot).items())
    ]
    document: JsonObject = {
        "selftest_fixture_roster_sha256": build_selftest_roster_sha256(),
        "dtype_denominator_id": DTYPE_DENOMINATOR_ID,
        "device_rows": [device_row],
        "predicate_rows": predicate_rows,
        "training_state_residency": training_state_residency_rows(),
        "repeatability": project_repeatability(training_state_residency_rows()),
    }
    verify_advertisement_joins(document)
    return document


def verify_advertisement_joins(document: JsonObject) -> None:
    """Refuse any advertised boolean or route predicate that its predicate row contradicts.

    PROTOCOL-001 section 9 rule: the same predicate drives advertisement and refusal, so every
    dtype-row boolean equals its registered predicate row and every not-applicable fact slot
    (instruction-route tiles or topology) names a false row with its registration's false reason.
    """

    rows: dict[str, JsonObject] = {}
    for row in _objects(document.get("predicate_rows")):
        predicate_id = row.get("predicate_id")
        if type(predicate_id) is not str or predicate_id in rows:
            raise CapabilityProjectionError("predicate rows need unique string identities")
        validate_predicate_answer(
            row,
            dtype_answer=any(
                predicate_id == dtype_predicate_id(dtype, kind)
                for dtype in CAPABILITY_DTYPE_DENOMINATOR
                for kind in _DTYPE_FIELDS
            ),
        )
        rows[predicate_id] = row
    if set(rows) != set(PREDICATE_FALSE_REASONS):
        raise CapabilityProjectionError("predicate rows differ from the registered predicates")
    for device_row in _objects(document.get("device_rows")):
        for dtype_row in _objects(device_row.get("dtype_capabilities")):
            dtype = ElementDataType.from_identifier(str(dtype_row.get("dtype")))
            for field in _DTYPE_FIELDS:
                predicate = rows[dtype_predicate_id(dtype, field)]
                value = predicate.get("predicate_value")
                advertised = dtype_row.get(field)
                if type(value) is not type(advertised) or value != advertised:
                    raise CapabilityProjectionError(f"{dtype.identifier} {field} disagrees")
        routes = _objects(device_row.get("instruction_routes"))
        slots = [route.get("native_matrix_tile_shapes") for route in routes]
        for slot in slots + _topology_slots(device_row.get("topology")):
            _verify_route_predicate(slot, rows)


def _topology_slots(topology: object) -> list[object]:
    hierarchy = topology.get("cache_hierarchy") if isinstance(topology, dict) else None
    levels = (
        [hierarchy.get(name) for name in ("l1", "l2", "llc")] if isinstance(hierarchy, dict) else []
    )
    if (
        not isinstance(topology, dict)
        or not levels
        or not all(isinstance(level, dict) for level in levels)
    ):
        raise CapabilityProjectionError("device row topology must be the closed topology object")
    named = ("compute_unit_count", "wave_width", "shared_memory_size")
    return [topology.get(name) for name in named] + [
        cast(JsonObject, level).get(field) for level in levels for field in _LEVEL_SLOTS
    ]


def _verify_route_predicate(slot: object, rows: Mapping[str, JsonObject]) -> None:
    if not isinstance(slot, dict) or slot.get("slot_state") != "not_applicable":
        return
    reference = slot.get("route_predicate")
    predicate_id = reference.get("predicate_id") if isinstance(reference, dict) else None
    row = rows.get(predicate_id) if type(predicate_id) is str else None
    if (
        row is None
        or not isinstance(reference, dict)
        or reference.get("predicate_value") is not False
        or row.get("predicate_value") is not False
        or slot.get("reason_code") != PREDICATE_FALSE_REASONS.get(str(predicate_id))
    ):
        raise CapabilityProjectionError("not-applicable route predicate is not its false row")


def _objects(value: object) -> list[JsonObject]:
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise CapabilityProjectionError("capabilities rows must be JSON object arrays")
    return cast(list[JsonObject], value)


def _predicate_values(
    snapshot: EngineCapabilitySnapshot,
) -> dict[str, tuple[CapabilityValue, RuntimeQueryBinding | None, str | None]]:
    provider = snapshot.provider_predicates
    values: dict[str, tuple[CapabilityValue, RuntimeQueryBinding | None, str | None]] = {
        provider_predicate_id("vector_instruction_route_present"): (
            provider.vector_instruction_route_present,
            provider.vector_instruction_route_query,
            None,
        ),
        provider_predicate_id("software_managed_shared_memory_route_present"): (
            provider.software_managed_shared_memory_route_present,
            provider.software_managed_shared_memory_route_query,
            None,
        ),
        TARGET_IDENTITY_PREDICATE_ID: (
            provider.target_identity_observed,
            provider.target_identity_observed_query,
            None,
        ),
    }
    for row in snapshot.dtype_capabilities:
        for field, query, missing in (
            ("type_present", row.type_present_query, row.type_present_missing_proof),
            (
                "library_accelerated",
                row.library_accelerated_query,
                row.library_accelerated_missing_proof,
            ),
            (
                "native_matrix_core_on_this_device",
                row.native_matrix_core_query,
                row.native_matrix_core_missing_proof,
            ),
        ):
            values[dtype_predicate_id(row.dtype, field)] = (getattr(row, field), query, missing)
    return values


class _EvidenceFactory:
    """Turn one engine runtime-query binding into a closed protocol evidence reference."""

    def __init__(
        self, publication: EvidencePublication, snapshot: EngineCapabilitySnapshot
    ) -> None:
        artifact = snapshot.evidence_artifact
        if (
            publication.artifact.byte_count != str(artifact.byte_count)
            or publication.artifact.sha256 != artifact.sha256
            or publication.producer_identity_sha256 != artifact.producer_identity_sha256
            or not publication.producer_argv
        ):
            raise CapabilityProjectionError("published evidence differs from the snapshot artifact")
        self._device_key = device_key(snapshot.device_identity)
        require_canonical_evidence_document(
            artifact.canonical_bytes,
            canonical_encode=rfc8785.dumps,
            expected=CapabilityEvidenceExpectation(
                byte_count=artifact.byte_count,
                sha256=artifact.sha256,
                device_key=self._device_key,
            ),
            error_type=CapabilityProjectionError,
        )
        self._artifact = CapabilityEvidenceDescriptor(
            path=publication.artifact.path,
            media_type=publication.artifact.media_type,
            byte_count=publication.artifact.byte_count,
            sha256=publication.artifact.sha256,
            producer_argv=publication.producer_argv,
            producer_identity_sha256=publication.producer_identity_sha256,
        )

    def __call__(self, binding: RuntimeQueryBinding) -> JsonObject:
        if (
            binding.evidence_byte_count != int(self._artifact.byte_count)
            or binding.evidence_sha256 != self._artifact.sha256
        ):
            raise CapabilityProjectionError("runtime query binds a different evidence artifact")
        executed_device = device_key(binding.executed_device_identity)
        if executed_device != self._device_key:
            raise CapabilityProjectionError(
                "capability evidence device key differs from the expected route device"
            )
        return runtime_query_evidence_reference(
            artifact=self._artifact,
            pointer=binding.evidence_json_pointer,
            # One executed assessment backs every fact, so its identity is the query identity.
            query_id=binding.assessment_identity,
            executed_device_identity=executed_device,
        )


def _slot[ValueT](
    slot: CapabilityFactSlot[ValueT],
    value_json: Callable[[ValueT], object],
    evidence: _EvidenceFactory,
) -> JsonObject:
    if slot.state is CapabilityFactState.REPORTED:
        assert slot.value is not None and slot.runtime_query is not None
        return {
            "slot_state": "reported",
            "value": value_json(slot.value),
            "provenance": evidence(slot.runtime_query),
        }
    if slot.state is CapabilityFactState.NOT_EXPOSED:
        assert slot.runtime_query is not None
        return {
            "slot_state": "not_exposed",
            "reason_code": slot.reason_code,
            "non_exposure_evidence": evidence(slot.runtime_query),
        }
    assert slot.route_predicate is not None
    return {
        "slot_state": "not_applicable",
        "reason_code": slot.reason_code,
        "route_predicate": {
            "predicate_id": slot.route_predicate.predicate_id,
            "predicate_value": slot.route_predicate.predicate_value,
        },
    }


def _text(value: str) -> object:
    return value


def _capacity(value: CacheCapacity) -> object:
    return {
        "bytes_per_instance": value.bytes_per_instance,
        "instance_count": value.instance_count,
        "sharing_scope_id": value.sharing_scope_id,
    }


def _tiles(value: tuple[NativeMatrixTileShape, ...]) -> object:
    return [{"m": shape.rows, "n": shape.columns, "k": shape.inner} for shape in value]


def _level(level: CacheLevel, evidence: _EvidenceFactory) -> JsonObject:
    return {
        "capacity": _slot(level.capacity, _capacity, evidence),
        "line_size": _slot(level.line_size, _text, evidence),
    }


def _topology(snapshot: EngineCapabilitySnapshot, evidence: _EvidenceFactory) -> JsonObject:
    topology = snapshot.topology
    hierarchy = topology.cache_hierarchy
    return {
        "compute_unit_count": _slot(topology.compute_unit_count, _text, evidence),
        "wave_width": _slot(topology.wave_width, _text, evidence),
        "cache_hierarchy": {
            "l1": _level(hierarchy.l1, evidence),
            "l2": _level(hierarchy.l2, evidence),
            "llc": _level(hierarchy.llc, evidence),
        },
        "shared_memory_size": _slot(topology.shared_memory_size, _text, evidence),
    }


__all__ = [
    "PREDICATE_FALSE_REASONS",
    "TARGET_IDENTITY_NOT_OBSERVED",
    "TARGET_IDENTITY_PREDICATE_ID",
    "CapabilityProjectionError",
    "EvidencePublication",
    "capabilities_document",
    "device_key",
    "verify_advertisement_joins",
]
