"""Runtime-query evidence and fact-slot composition for capability topology."""

from __future__ import annotations

from typing import Final, cast

from .capabilities import RUNTIME_QUERY_NOT_EXPOSED
from .capability_identity import (
    CapabilityDeviceIdentity,
    CapabilityEvidenceArtifact,
    CapabilitySnapshotError,
    bind_runtime_query,
)
from .capability_probe import CapabilityProbeObservations
from .capability_topology import (
    CacheCapacity,
    CacheHierarchy,
    CacheLevel,
    CapabilityFactSlot,
    CapabilityTopology,
)

_TOPOLOGY_FACT_IDS: Final = (
    "compute_unit_count",
    "wave_width",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
    "shared_memory_size",
)


def compose_capability_topology(
    observations: CapabilityProbeObservations,
    artifact: CapabilityEvidenceArtifact,
    device_identity: CapabilityDeviceIdentity,
) -> CapabilityTopology:
    """Compose the exact nine slots from directly queried runtime attributes."""

    queries = topology_query_documents(observations)
    slots: dict[str, CapabilityFactSlot[str]] = {}
    for index, query in enumerate(queries):
        fact_id = cast(str, query["fact_id"])
        if fact_id.endswith(".capacity"):
            continue
        pointer_prefix = f"/topology_queries/{index}"
        if query["query_result"] == "reported":
            slots[fact_id] = CapabilityFactSlot.reported(
                cast(str, query["value"]),
                bind_runtime_query(artifact, f"{pointer_prefix}/value", device_identity),
            )
        else:
            slots[fact_id] = CapabilityFactSlot.not_exposed(
                RUNTIME_QUERY_NOT_EXPOSED,
                bind_runtime_query(
                    artifact,
                    f"{pointer_prefix}/query_result",
                    device_identity,
                ),
            )
    return CapabilityTopology(
        slots["compute_unit_count"],
        slots["wave_width"],
        CacheHierarchy(
            _cache_level(artifact, device_identity, queries, slots, "l1"),
            _cache_level(artifact, device_identity, queries, slots, "l2"),
            _cache_level(artifact, device_identity, queries, slots, "llc"),
        ),
        slots["shared_memory_size"],
    )


def _cache_level(
    artifact: CapabilityEvidenceArtifact,
    device_identity: CapabilityDeviceIdentity,
    queries: list[dict[str, object]],
    slots: dict[str, CapabilityFactSlot[str]],
    level: str,
) -> CacheLevel:
    prefix = f"cache_hierarchy.{level}"
    return CacheLevel(
        _cache_capacity_slot(artifact, device_identity, queries, f"{prefix}.capacity"),
        slots[f"{prefix}.line_size"],
    )


def _cache_capacity_slot(
    artifact: CapabilityEvidenceArtifact,
    device_identity: CapabilityDeviceIdentity,
    queries: list[dict[str, object]],
    fact_id: str,
) -> CapabilityFactSlot[CacheCapacity]:
    index = _TOPOLOGY_FACT_IDS.index(fact_id)
    query = queries[index]
    if query["query_result"] == "reported":
        raise CapabilitySnapshotError("runtime adapter did not expose a complete cache capacity")
    slot: CapabilityFactSlot[CacheCapacity] = CapabilityFactSlot.not_exposed(
        RUNTIME_QUERY_NOT_EXPOSED,
        bind_runtime_query(
            artifact,
            f"/topology_queries/{index}/query_result",
            device_identity,
        ),
    )
    return slot


def topology_query_documents(
    observations: CapabilityProbeObservations,
) -> list[dict[str, object]]:
    """Return ordered reported/non-exposed runtime attribute observations."""

    runtime = observations.runtime_device
    raw_values = {
        "compute_unit_count": (runtime.compute_unit_count, "multi_processor_count"),
        "wave_width": (runtime.wave_width, "warp_size"),
        "shared_memory_size": (
            runtime.shared_memory_per_block,
            "shared_memory_per_block",
        ),
        "cache_hierarchy.l1.line_size": (
            runtime.l1_cache_line_bytes,
            "L1_cache_line_size",
        ),
        "cache_hierarchy.l2.line_size": (
            runtime.l2_cache_line_bytes,
            "L2_cache_line_size",
        ),
        "cache_hierarchy.llc.line_size": (
            runtime.llc_cache_line_bytes,
            "LLC_cache_line_size",
        ),
    }
    incomplete_capacity_values = {
        "cache_hierarchy.l1.capacity": (
            runtime.l1_cache_total_bytes,
            "L1_cache_size",
        ),
        "cache_hierarchy.l2.capacity": (
            runtime.l2_cache_total_bytes,
            "L2_cache_size",
        ),
        "cache_hierarchy.llc.capacity": (
            runtime.llc_cache_total_bytes,
            "LLC_cache_size",
        ),
    }
    queries: list[dict[str, object]] = []
    for fact_id in _TOPOLOGY_FACT_IDS:
        if fact_id in raw_values:
            value, runtime_property = raw_values[fact_id]
            if value is not None:
                queries.append(
                    {
                        "fact_id": fact_id,
                        "query_result": "reported",
                        "runtime_property": runtime_property,
                        "value": str(value),
                    }
                )
                continue
        query = _non_exposure_query(
            fact_id,
            raw_values,
            incomplete_capacity_values,
        )
        queries.append(query)
    return queries


def _non_exposure_query(
    fact_id: str,
    raw_values: dict[str, tuple[int | None, str]],
    incomplete_capacity_values: dict[str, tuple[int | None, str]],
) -> dict[str, object]:
    query: dict[str, object] = {
        "fact_id": fact_id,
        "query_result": "not_exposed",
        "reason_code": RUNTIME_QUERY_NOT_EXPOSED,
    }
    if fact_id in incomplete_capacity_values:
        incomplete_value, runtime_property = incomplete_capacity_values[fact_id]
        query["runtime_property"] = runtime_property
        query["runtime_property_exposed"] = incomplete_value is not None
        if incomplete_value is not None:
            query["observed_incomplete_total_bytes"] = str(incomplete_value)
            query["missing_protocol_fields"] = [
                "bytes_per_instance",
                "instance_count",
                "sharing_scope_id",
            ]
    elif fact_id in raw_values:
        query["runtime_property"] = raw_values[fact_id][1]
        query["runtime_property_exposed"] = False
    return query


__all__ = ["compose_capability_topology", "topology_query_documents"]
