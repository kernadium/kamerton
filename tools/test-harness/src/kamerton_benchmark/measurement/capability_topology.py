"""Non-.NET route capability evidence-reference and topology slot authentication."""

from __future__ import annotations

import re

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_exact_fields,
    require_object,
    require_string,
    resolve_json_pointer,
)

_TOPOLOGY_PATHS = (
    ("compute_unit_count",),
    ("wave_width",),
    ("shared_memory_size",),
    ("cache_hierarchy", "l1", "capacity"),
    ("cache_hierarchy", "l1", "line_size"),
    ("cache_hierarchy", "l2", "capacity"),
    ("cache_hierarchy", "l2", "line_size"),
    ("cache_hierarchy", "llc", "capacity"),
    ("cache_hierarchy", "llc", "line_size"),
)
_NOT_APPLICABLE_PREDICATES = {
    "shared_memory_size": "software_managed_shared_memory_route_present",
    "wave_width": "vector_instruction_route_present",
}
_TWO_POINTER_PARTS = 2
_THREE_POINTER_PARTS = 3
_ARRAY_INDEX = re.compile(r"^(?:0|[1-9][0-9]*)\Z", flags=re.ASCII)


def is_array_index(segment: str) -> bool:
    """Return True only for canonical RFC 6901 non-negative decimal array indices."""
    return _ARRAY_INDEX.fullmatch(segment) is not None


def strict_json_equal(left: JsonValue, right: JsonValue) -> bool:
    """Compare JSON values recursively without Python bool/int equality conflation."""
    if type(left) is not type(right):
        return False
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            strict_json_equal(first, second) for first, second in zip(left, right, strict=True)
        )
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            strict_json_equal(left[key], right[key]) for key in left
        )
    return left == right


def pointer_segments(pointer: str) -> list[str]:
    """Decode RFC 6901 segments of an absolute JSON pointer; return empty on non-absolute."""
    if not pointer.startswith("/"):
        return []
    return [segment.replace("~1", "/").replace("~0", "~") for segment in pointer[1:].split("/")]


def verify_evidence_reference(
    reference: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    key: JsonObject,
    *,
    predicate: tuple[str, bool] | None = None,
) -> str:
    """Verify artifact, producer, provenance-class and device-key binding for one reference."""
    pointer = require_string(reference.get("evidence_json_pointer"), "answer pointer")
    provenance_class = require_string(reference.get("provenance_class"), "provenance class")
    if (
        not isinstance(evidence.get("producer_identity_sha256"), str)
        or not strict_json_equal(
            reference.get("producer_identity_sha256"), evidence["producer_identity_sha256"]
        )
        or not strict_json_equal(reference.get("producer_exit_code"), 0)
        or any(
            not strict_json_equal(reference.get(left), output[right])
            for left, right in (
                ("evidence_path", "path"),
                ("evidence_media_type", "media_type"),
                ("evidence_byte_count", "byte_count"),
                ("evidence_sha256", "sha256"),
            )
        )
    ):
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer evidence does not join")
    if provenance_class == "runtime_query":
        query_id = reference.get("query_id")
        if (
            not isinstance(query_id, str)
            or not query_id.strip()
            or not strict_json_equal(reference.get("executed_device_identity"), key)
        ):
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer evidence does not join")
        return pointer
    if provenance_class == "compile_target":
        if not strict_json_equal(reference.get("target_identity"), key["target_identity"]) or (
            predicate is not None
            and not strict_json_equal(
                reference.get("capability_predicate"),
                {"predicate_id": predicate[0], "predicate_value": predicate[1]},
            )
        ):
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer evidence does not join")
        return pointer
    raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "proven answer evidence does not join")


def verify_route_topology(
    device: JsonObject,
    evidence: JsonObject,
    output: JsonObject,
    key: JsonObject,
    predicate_by_id: dict[str, JsonValue],
) -> None:
    """Verify every topology slot on a non-.NET device row against retained evidence."""
    topology = require_object(device.get("topology"), "capability topology")
    prefix = ".".join(str(key[name]) for name in ("engine_id", "backend_id", "provider_id"))
    for path in _TOPOLOGY_PATHS:
        slot = topology
        for part in path:
            slot = require_object(slot.get(part), f"topology slot {'.'.join(path)}")
        fact_id = ".".join(path)
        state = require_string(slot.get("slot_state"), f"topology slot_state {fact_id}")
        if state == "reported":
            _verify_reported_slot(slot, fact_id, evidence, output, key)
        elif state == "not_exposed":
            _verify_not_exposed_slot(slot, fact_id, evidence, output, key)
        elif state == "not_applicable":
            _verify_not_applicable_slot(slot, fact_id, prefix, predicate_by_id)
        else:
            raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "unknown topology slot state")


def _verify_reported_slot(
    slot: JsonObject,
    fact_id: str,
    evidence: JsonObject,
    output: JsonObject,
    key: JsonObject,
) -> None:
    if "value" not in slot:
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "reported topology slot lacks value")
    reference = require_object(slot.get("provenance"), f"topology provenance {fact_id}")
    pointer = verify_evidence_reference(reference, evidence, output, key)
    if not strict_json_equal(
        resolve_json_pointer(evidence, pointer), slot["value"]
    ) or not _pointer_matches_fact(evidence, pointer, fact_id, slot_state="reported"):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "reported topology slot differs from evidence"
        )


def _verify_not_exposed_slot(
    slot: JsonObject,
    fact_id: str,
    evidence: JsonObject,
    output: JsonObject,
    key: JsonObject,
) -> None:
    reason = require_string(slot.get("reason_code"), f"topology reason {fact_id}")
    if not reason.strip():
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "topology non-exposure reason is blank")
    reference = require_object(
        slot.get("non_exposure_evidence"), f"topology non-exposure evidence {fact_id}"
    )
    pointer = verify_evidence_reference(reference, evidence, output, key)
    target = resolve_json_pointer(evidence, pointer)
    if not _pointer_matches_fact(evidence, pointer, fact_id, slot_state="not_exposed"):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "topology non-exposure points to another fact"
        )
    segments = pointer_segments(pointer)
    if segments[0] == "topology_queries":
        parent = resolve_json_pointer(evidence, f"/topology_queries/{segments[1]}")
        if (
            target != "not_exposed"
            or not isinstance(parent, dict)
            or parent.get("reason_code") != reason
        ):
            raise BenchmarkError(
                "BENCH_ROUTE_CAPABILITY", "topology non-exposure reason differs from evidence"
            )
        return
    if (
        isinstance(target, dict)
        and target.get("slot_state") == "not_exposed"
        and target.get("reason_code") == reason
    ):
        return
    raise BenchmarkError(
        "BENCH_ROUTE_CAPABILITY", "topology non-exposure slot differs from evidence"
    )


def _verify_not_applicable_slot(
    slot: JsonObject, fact_id: str, prefix: str, predicate_by_id: dict[str, JsonValue]
) -> None:
    reason = require_string(slot.get("reason_code"), f"topology reason {fact_id}")
    if not reason.strip():
        raise BenchmarkError("BENCH_ROUTE_CAPABILITY", "topology not-applicable reason is blank")
    route_predicate = require_object(
        slot.get("route_predicate"), f"topology route predicate {fact_id}"
    )
    require_exact_fields(
        route_predicate, frozenset({"predicate_id", "predicate_value"}), "topology route predicate"
    )
    predicate_id = require_string(route_predicate["predicate_id"], "topology predicate id")
    expected_kind = _NOT_APPLICABLE_PREDICATES.get(fact_id)
    if (
        expected_kind is None
        or predicate_id != f"{prefix}.{expected_kind}"
        or route_predicate["predicate_value"] is not False
        or predicate_by_id.get(predicate_id) is not False
    ):
        raise BenchmarkError(
            "BENCH_ROUTE_CAPABILITY", "topology not-applicable predicate does not join"
        )


def _pointer_matches_reported_fact(evidence: JsonObject, segments: list[str], fact_id: str) -> bool:
    if (
        len(segments) == _THREE_POINTER_PARTS
        and segments[0] == "topology_queries"
        and segments[2] == "value"
        and isinstance(evidence.get("topology_queries"), list)
        and is_array_index(segments[1])
    ):
        parent = resolve_json_pointer(evidence, f"/topology_queries/{segments[1]}")
        return (
            isinstance(parent, dict)
            and parent.get("fact_id", parent.get("slot_identifier")) == fact_id
            and parent.get("query_result", parent.get("slot_state")) in {None, "reported"}
        )
    if (
        len(segments) == _THREE_POINTER_PARTS
        and segments[0] == "topology_slots"
        and segments[1] == fact_id
        and segments[2] == "value"
    ):
        slots = evidence.get("topology_slots")
        parent = slots.get(fact_id) if isinstance(slots, dict) else None
        return isinstance(parent, dict) and parent.get("slot_state") == "reported"
    if segments == ["portable_runtime_query", "selected_f32_lanes"]:
        return fact_id == "wave_width" and isinstance(evidence.get("portable_runtime_query"), dict)
    return False


def _pointer_matches_not_exposed_fact(
    evidence: JsonObject, segments: list[str], fact_id: str
) -> bool:
    if (
        len(segments) == _THREE_POINTER_PARTS
        and segments[0] == "topology_queries"
        and segments[2] in {"query_result", "slot_state"}
        and isinstance(evidence.get("topology_queries"), list)
        and is_array_index(segments[1])
    ):
        parent = resolve_json_pointer(evidence, f"/topology_queries/{segments[1]}")
        return (
            isinstance(parent, dict)
            and parent.get("fact_id", parent.get("slot_identifier")) == fact_id
        )
    if len(segments) == _TWO_POINTER_PARTS and segments[0] in {
        "topology_slots",
        "topology_non_exposure_results",
    }:
        return segments[1] == fact_id and isinstance(evidence.get(segments[0]), dict)
    return False


def _pointer_matches_fact(
    evidence: JsonObject, pointer: str, fact_id: str, *, slot_state: str
) -> bool:
    segments = pointer_segments(pointer)
    if slot_state == "reported":
        return _pointer_matches_reported_fact(evidence, segments, fact_id)
    if slot_state == "not_exposed":
        return _pointer_matches_not_exposed_fact(evidence, segments, fact_id)
    return False


__all__ = [
    "is_array_index",
    "pointer_segments",
    "strict_json_equal",
    "verify_evidence_reference",
    "verify_route_topology",
]
