# Contract: PROTOCOL-001 topology.cache_hierarchy.rules. A reported capacity needs bytes per
# instance, instance count and a registered sharing scope; hipDeviceProp_t exposes none of the
# three, so the device route never reports a capacity.
const _RUNNER_DEVICE_CAPACITY_FACTS = (
    "cache_hierarchy.l1.capacity",
    "cache_hierarchy.l2.capacity",
    "cache_hierarchy.llc.capacity",
)

"""The assessment identity: SHA-256 of the canonical evidence document without that member."""
function _runner_device_assessment_identity(document::_JsonObject)
    members = filter(member -> member.first != "assessment_identity", document.members)
    return bytes2hex(sha256(_canonical_json(_JsonObject(members))))
end

function _runner_device_topology_expectation(value, index::Int)
    raw = value isa _JsonObject ? Dict(value.members) : Dict{String,Any}()
    state = get(raw, "query_result", nothing)
    fact_id = _RUNNER_TOPOLOGY_SLOT_IDS[index]
    if state == "reported"
        row = _runner_closed_object(
            value,
            ("fact_id", "query_result", "runtime_property", "value"),
            "device topology query",
        )
        fact_id in _RUNNER_DEVICE_CAPACITY_FACTS && throw(
            RunnerError(
                :invalid_result,
                "the device route cannot report an incomplete cache capacity",
            ),
        )
        _runner_capability_positive_u64(row["value"], "device topology value")
        expectation = _RunnerTopologyExpectation(
            :reported,
            "/topology_queries/$(index - 1)/value",
            row["value"],
            nothing,
        )
    else
        row = _runner_closed_object(
            value,
            ("fact_id", "query_result", "reason_code", "runtime_property"),
            "device topology query",
        )
        state == "not_exposed" && row["reason_code"] == _RUNNER_NOT_EXPOSED_REASON || throw(
            RunnerError(
                :invalid_result,
                "device topology non-exposure evidence is invalid",
            ),
        )
        expectation = _RunnerTopologyExpectation(
            :not_exposed,
            "/topology_queries/$(index - 1)/query_result",
            nothing,
            nothing,
        )
    end
    _runner_string(row["fact_id"], "device topology fact_id") == fact_id || throw(
        RunnerError(:invalid_result, "device topology fact order or identity is invalid"),
    )
    _runner_capability_nonblank(row["runtime_property"], "device topology runtime_property")
    return expectation
end

function _runner_device_topology_expectations(value)
    rows = _runner_array(value, "device topology_queries")
    length(rows) == length(_RUNNER_TOPOLOGY_SLOT_IDS) || throw(
        RunnerError(:invalid_result, "device topology query denominator is incomplete"),
    )
    return Dict{String,_RunnerTopologyExpectation}(
        _RUNNER_TOPOLOGY_SLOT_IDS[index] =>
            _runner_device_topology_expectation(rows[index], index) for
        index in eachindex(rows)
    )
end
