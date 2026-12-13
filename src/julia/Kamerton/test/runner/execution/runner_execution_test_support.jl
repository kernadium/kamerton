# Declared-route selection and synthetic execution results shared by runner fixtures.
function runner_declared_execution(
    engine,
    device;
    backend = nothing,
    include_not_started = false,
)
    core = Kamerton
    row = only(
        row for
        row in core._runner_declared_execution_routes(engine; include_not_started) if
        row["device_id"] == device &&
            (isnothing(backend) || row["backend_id"] == backend)
    )
    return core._runner_execution(core._parse_json(core._canonical_json(row)))
end

function _result_from_report(request, exit_code, mutation = identity)
    document = RunnerTestSupport.report_document(request, exit_code, ())
    mutation(document)
    return RunnerExecutionResult(exit_code, RunnerTestSupport._canonical_json(document))
end

function runner_session_test_command(kind, sequence; fields...)
    return Dict{String,Any}(
        "kind" => kind,
        "sequence" => sequence,
        (String(name) => value for (name, value) in fields)...,
    )
end

function runner_session_test_stream(values...)
    stream = IOBuffer()
    for value in values
        Kamerton._runner_session_write_frame(stream, value)
    end
    seekstart(stream)
    return stream
end
