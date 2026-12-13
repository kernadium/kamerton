"""Executed cache-query API non-exposure, never physical cache absence.

HSA cache enumeration exposes raw names/levels/sizes, retained independently.
Those results do not expose a capacity triplet, per-level line size or last-
level designation. Agent-wide cacheline is observed but never reused by level.
Only a complete successful actual query may produce this scoped verdict.
"""

from kamerton_mojo.engine.max_gpu.cache.max_gpu_cache_facts import (
    MaxGpuCacheQueryFacts,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_facts import (
    MaxGpuCapabilityQueryError,
)
from kamerton_mojo.engine.max_gpu.max_gpu_topology_facts import (
    MaxGpuTopologyObservation,
    validate_max_gpu_topology,
)


def bind_max_cache_topology_non_exposure(
    facts: MaxGpuCacheQueryFacts,
    mut topology: List[MaxGpuTopologyObservation],
) raises MaxGpuCapabilityQueryError:
    validate_max_gpu_topology(topology, False)
    if not facts.valid():
        raise MaxGpuCapabilityQueryError.invalid_observation
    if not facts.observed():
        return
    for record in facts.records:
        if (
            record.level_status != 0
            or record.size_status != 0
            or record.level == 0
            or record.name_length_status != 0
            or not record.name_status
            or record.name_status.value() != 0
        ):
            return
    for index in range(3, 9):
        # Scope is this actually executed enumeration/API, not the hardware's
        # existence or capacity. No missing field is assigned a fabricated value.
        topology[
            index
        ].query_identifier = "max_hip_full_pci_to_unique_hsa_cache_records_v1"
        topology[
            index
        ].observation_scope = (
            "selected_unique_hsa_agent_full_pci.hsa_cache_info"
        )
        var reason = String(
            "max_hsa_cache_query_per_level_line_size_not_exposed"
        )
        if topology[index].slot_identifier.endswith(".capacity"):
            reason = "max_hsa_cache_query_capacity_triplet_not_exposed"
        topology[index].non_exposure_reason = Optional(reason)
    validate_max_gpu_topology(topology, False)
