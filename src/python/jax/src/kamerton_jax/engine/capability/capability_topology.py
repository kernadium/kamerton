"""Nine private direct-property queries, not inferred topology or public fact slots."""

from dataclasses import dataclass

# core_count is the GPU Device property used by the pinned JAX abstract-device
# projection. Other names are explicit queries, not assertions that JAX exposes
# them. A missing property must be observed on the selected executing Device.
TOPOLOGY_RUNTIME_PROPERTIES = (
    ("compute_unit_count", "core_count"),
    ("wave_width", "warp_size"),
    ("cache_hierarchy.l1.capacity", "L1_cache_size"),
    ("cache_hierarchy.l1.line_size", "L1_cache_line_size"),
    ("cache_hierarchy.l2.capacity", "L2_cache_size"),
    ("cache_hierarchy.l2.line_size", "L2_cache_line_size"),
    ("cache_hierarchy.llc.capacity", "LLC_cache_size"),
    ("cache_hierarchy.llc.line_size", "LLC_cache_line_size"),
    ("shared_memory_size", "shared_memory_per_block"),
)


@dataclass(frozen=True, slots=True)
class TopologyPropertyObservation:
    """One actual property result; cache total bytes do not determine capacity scope/count."""

    fact_id: str
    runtime_property: str
    property_exposed: bool
    raw_value: int | None

    def __post_init__(self) -> None:
        if (self.fact_id, self.runtime_property) not in TOPOLOGY_RUNTIME_PROPERTIES:
            raise ValueError("topology observation is outside the closed property denominator")
        if type(self.property_exposed) is not bool:
            raise ValueError("topology property exposure must be an exact boolean")
        if self.property_exposed:
            if type(self.raw_value) is not int or not 0 < self.raw_value < (1 << 64):
                raise ValueError("exposed topology property is not positive u64")
        elif self.raw_value is not None:
            raise ValueError("unexposed topology property must not invent a value")


def topology_query_documents(
    observations: tuple[TopologyPropertyObservation, ...],
) -> tuple[dict[str, object], ...]:
    """Retain all nine executed queries, including actual incomplete cache totals.

    A total cache size does not supply bytes_per_instance, instance_count or a
    registered sharing_scope_id. Such an observation is incomplete, not zero,
    not an unsupported predicate and not a fabricated complete cache capacity.
    """
    if (
        type(observations) is not tuple
        or any(type(row) is not TopologyPropertyObservation for row in observations)
        or tuple((row.fact_id, row.runtime_property) for row in observations)
        != TOPOLOGY_RUNTIME_PROPERTIES
    ):
        raise ValueError("topology queries differ from the complete ordered denominator")
    documents: list[dict[str, object]] = []
    for row in observations:
        document: dict[str, object] = {
            "fact_id": row.fact_id,
            "runtime_property": row.runtime_property,
            "runtime_property_exposed": row.property_exposed,
        }
        if row.fact_id.endswith(".capacity") or not row.property_exposed:
            document.update(
                query_result="not_exposed",
                reason_code="runtime_query_not_exposed",
            )
            if row.property_exposed:
                document["observed_incomplete_total_bytes"] = str(row.raw_value)
                document["missing_protocol_fields"] = [
                    "bytes_per_instance",
                    "instance_count",
                    "sharing_scope_id",
                ]
        else:
            document.update(query_result="reported", value=str(row.raw_value))
        documents.append(document)
    return tuple(documents)
