"""PROTOCOL-001: source-owned full routes, ordered by their canonical SHA-256.

OpenBLAS keeps the parameters and optimizer state in CPU memory. Reactant keeps
the trajectory on the selected CPU or GPU, reads scalar losses while training,
and exports the checkpoint at the end. This declaration does not prove the
device's capabilities or the numerical accuracy of either implementation.
"""
function _runner_training_state_residency(engine::String)
    routes = _runner_declared_execution_routes(engine; include_not_started = true)
    sort!(routes; by = route -> bytes2hex(sha256(_canonical_json(route))))
    return Any[
        Dict{String,Any}(
            "resolved_execution" => route,
            "status" => only(
                declaration.training_status for
                declaration in _JULIA_EXECUTION_DECLARATIONS if
                declaration.provider == route["provider_id"]
            ),
        ) for route in routes
    ]
end

"""Source-owned default property; discovery performs no independent comparison or cost test."""
function _runner_repeatability(engine::String)
    return Any[
        Dict{String,Any}(
            "resolved_execution" => row["resolved_execution"],
            "declaration" => "repeatable",
            "status" => "not_assessed",
        ) for row in _runner_training_state_residency(engine)
    ]
end

function _runner_validate_repeatability(value, engine::String)
    rows = _runner_array(value, "repeatability")
    _canonical_json(rows) == _canonical_json(_runner_repeatability(engine)) || throw(
        RunnerError(
            :invalid_result,
            "repeatability differs from its unassessed route declaration",
        ),
    )
    return nothing
end

function _runner_validate_route_declarations(result, engine::String)
    _runner_validate_training_state_residency(result["training_state_residency"], engine)
    _runner_validate_repeatability(result["repeatability"], engine)
    return nothing
end

function _runner_validate_training_state_residency(value, engine::String)
    expected = Dict(
        bytes2hex(sha256(_canonical_json(row["resolved_execution"]))) =>
            (_canonical_json(row["resolved_execution"]), row["status"]) for
        row in _runner_training_state_residency(engine)
    )
    rows = _runner_array(value, "training_state_residency")
    length(rows) == length(expected) ||
        throw(RunnerError(:invalid_result, "training residency route denominator differs"))
    previous = ""
    for value in rows
        row = _runner_closed_object(
            value,
            ("resolved_execution", "status"),
            "training residency row",
        )
        bytes = _canonical_json(row["resolved_execution"])
        digest = bytes2hex(sha256(bytes))
        previous < digest && haskey(expected, digest) && first(expected[digest]) == bytes ||
            throw(
                RunnerError(
                    :invalid_result,
                    "training residency routes differ or are unordered",
                ),
            )
        row["status"] in ("implemented", "not_started") ||
            throw(RunnerError(:invalid_result, "training residency status is invalid"))
        row["status"] == last(expected[digest]) || throw(
            RunnerError(
                :invalid_result,
                "training residency status differs from its declaration",
            ),
        )
        previous = digest
    end
    return nothing
end
