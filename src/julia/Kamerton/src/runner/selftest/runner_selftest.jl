function _runner_selftest_selected_rows(
    execution::ExecutionConfiguration,
    inventory_bytes::Vector{UInt8},
)
    roster = _runner_declared_selftest_roster(execution.engine_id, inventory_bytes)
    route_sha = bytes2hex(sha256(_canonical_json(_execution_object(execution))))
    selected = [
        Dict(value.members) for value in _parse_json(roster) if
        !occursin("__", Dict(value.members)["fixture_id"]) ||
            endswith(Dict(value.members)["fixture_id"], "__" * route_sha)
    ]
    length(selected) == 6 &&
    count(row -> Dict(row["comparison"].members)["kind"] == "exact_bytes", selected) == 4 ||
        throw(
            RunnerError(
                :invalid_selftest_fixture,
                "selftest selected roster must contain exactly four common and two exact-route rows",
            ),
        )
    return (; roster_sha256 = bytes2hex(sha256(roster)), rows = selected)
end

function _runner_selftest_completed_result(request, selected, results)
    length(results) == 6 &&
    Tuple(result["fixture_id"] for result in results) ==
    Tuple(row["fixture_id"] for row in selected.rows) || throw(
        RunnerError(
            :invalid_result,
            "selftest execution did not complete its exact roster",
        ),
    )
    passed = all(result -> result["verdict"] == "pass", results)
    error =
        passed ? nothing :
        Dict{String,Any}(
            # A mismatch outranks missing evidence in another row.
            "reason_code" => (
                any(result -> result["verdict"] == "fail", results) ?
                "selftest_mismatch" : "selftest_no_evidence"
            ),
            "message" => "the completed six-row selftest did not produce six passing comparisons",
        )
    ordinary = _runner_forward_result(request, passed ? 0 : 1, (), error)
    document = Dict(_parse_json(_runner_bytes(ordinary.report_bytes)).members)
    provenance = Dict(document["provenance"].members)
    provenance["selftest"] =
        Dict("fixture_roster_sha256" => selected.roster_sha256, "results" => results)
    document["provenance"] = provenance
    return RunnerExecutionResult(ordinary.exit_code, _canonical_json(document))
end

function _runner_execute_selftest(executor::AbstractRunnerExecutor, request::RunnerRequest)
    _require_authenticated_runner_request(request)
    # Resolve the complete route before reading fixtures or invoking any product.
    try
        _runner_admit_selftest_execution(executor, request.requested_execution)
        bytes = _runner_read_selftest_inventory()
        inventory = _runner_selftest_inventory(bytes)
        selected = _runner_selftest_selected_rows(request.requested_execution, bytes)
        context = _runner_selftest_fixture_context(inventory)
        results = Any[]
        for row in selected.rows
            result = if Dict(row["comparison"].members)["kind"] == "exact_bytes"
                _runner_selftest_exact_result(context, row)
            elseif row["purpose"] == "graph_case1a_forward_backward"
                _runner_selftest_graph_result(
                    context,
                    row,
                    request.requested_execution,
                    executor,
                )
            elseif row["purpose"] == "optimizer_apply_kat"
                _runner_selftest_optimizer_result(
                    context,
                    row,
                    request.requested_execution,
                    executor,
                )
            else
                throw(
                    RunnerError(
                        :invalid_selftest_fixture,
                        "selftest purpose is not in retained roster",
                    ),
                )
            end
            push!(results, result)
        end
        return _runner_selftest_completed_result(request, selected, results)
    catch error
        error isa Union{InterruptException,_RunnerObservedCapabilityRefusal} && rethrow()
        return _runner_selftest_failure(request, error)
    end
end

"""Report a selftest that could not complete its roster.

Fixture, inventory and I/O faults are exit 4. A capability refusal without a registered
predicate, such as the CPU route's blockwise-q8 refusal in the optimizer row, fails the
selftest with exit 1 as it does for the training verbs; it never becomes an exit-5 refusal.
"""
function _runner_selftest_failure(request::RunnerRequest, error)
    if error isa Union{
        ConfigurationError,
        DiagnosticError,
        TensorPackFormatError,
        TensorPackResourceError,
        SystemError,
        Base.IOError,
    } ||
       error isa RunnerError &&
       error.code in (:invalid_selftest_fixture, :invalid_request, :invalid_result)
        record = Dict{String,Any}(
            "reason_code" => "invalid_selftest_fixture",
            "message" => sprint(showerror, error),
        )
        return _runner_forward_result(request, 4, (), record)
    end
    error isa CapabilityRefused &&
        return _runner_native_execution_failure(request, error; operation = "selftest")
    return _runner_operation_failure(request, error, "selftest")
end
