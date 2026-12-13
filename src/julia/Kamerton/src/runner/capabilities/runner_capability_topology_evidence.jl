const _RUNNER_TOPOLOGY_FACT_IDS = (
    "compute_unit_count",
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l1.line_size",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.l2.line_size",
    "cache_hierarchy.llc.capacity",
    "cache_hierarchy.llc.line_size",
)
const _RUNNER_NOT_EXPOSED_REASON = "runtime_query_not_exposed"
# Contract: PROTOCOL-001 capabilities.topology, the nine fact slots in wire order; the host
# evidence queries the same order without the two route-owned slots.
const _RUNNER_TOPOLOGY_SLOT_IDS = (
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

"""What one topology fact slot must be, derived from the retained evidence of its route."""
struct _RunnerTopologyExpectation
    state::Symbol
    pointer::String
    value::Union{Nothing,String}
    route_kind::Union{Nothing,String}
end

function _runner_host_topology_expectations()
    expectations = Dict{String,_RunnerTopologyExpectation}()
    for (index, fact_id) in enumerate(_RUNNER_TOPOLOGY_FACT_IDS)
        expectations[fact_id] = _RunnerTopologyExpectation(
            :not_exposed,
            "/topology_queries/$(index - 1)/query_result",
            nothing,
            nothing,
        )
    end
    expectations["wave_width"] =
        _RunnerTopologyExpectation(:not_applicable, "", nothing, _RUNNER_VECTOR_ROUTE_KIND)
    expectations["shared_memory_size"] = _RunnerTopologyExpectation(
        :not_applicable,
        "",
        nothing,
        _RUNNER_SHARED_MEMORY_ROUTE_KIND,
    )
    return expectations
end

function _runner_validate_topology_queries(value)
    rows = _runner_array(value, "capability topology_queries")
    length(rows) == length(_RUNNER_TOPOLOGY_FACT_IDS) || throw(
        RunnerError(:invalid_result, "capability topology query denominator is incomplete"),
    )
    for index in eachindex(rows)
        row = _runner_closed_object(
            rows[index],
            ("fact_id", "query_result", "reason_code"),
            "capability topology query",
        )
        _runner_string(row["fact_id"], "topology fact_id") ==
        _RUNNER_TOPOLOGY_FACT_IDS[index] || throw(
            RunnerError(
                :invalid_result,
                "capability topology fact order or identity is invalid",
            ),
        )
        _runner_string(row["query_result"], "topology query_result") == "not_exposed" &&
        _runner_string(row["reason_code"], "topology reason_code") ==
        _RUNNER_NOT_EXPOSED_REASON || throw(
            RunnerError(
                :invalid_result,
                "capability topology non-exposure evidence is invalid",
            ),
        )
    end
    return nothing
end
