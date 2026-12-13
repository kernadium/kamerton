struct RunnerExecutionResult
    exit_code::Int
    report_bytes::String
    outputs::Tuple

    function RunnerExecutionResult(
        exit_code,
        report_bytes::AbstractVector{UInt8},
        outputs = (),
    )
        exit_code isa Integer && !(exit_code isa Bool) && 0 <= exit_code <= 5 ||
            throw(RunnerError(:invalid_result, "execution result has an unknown exit code"))
        owned_report = _runner_owned_bytes(report_bytes)
        !isempty(owned_report) ||
            throw(RunnerError(:invalid_result, "a reached operation must return a report"))
        captured_outputs = Tuple(outputs)
        all(output -> output isa RunnerArtifactPayload, captured_outputs) || throw(
            RunnerError(:invalid_result, "execution outputs must be produced artifacts"),
        )
        exit_code == 0 ||
            isempty(captured_outputs) ||
            throw(
                RunnerError(
                    :invalid_result,
                    "a non-success result cannot carry output artifacts",
                ),
            )
        return new(Int(exit_code), owned_report, captured_outputs)
    end
end

struct RunnerSingleRequestResult
    exit_code::Int
    report_published::Bool
    report_bytes::String

    function RunnerSingleRequestResult(
        exit_code,
        report_published,
        report_bytes::AbstractVector{UInt8},
    )
        exit_code isa Integer && !(exit_code isa Bool) && 0 <= exit_code <= 5 || throw(
            RunnerError(:invalid_result, "single-request result has an unknown exit code"),
        )
        report_published isa Bool ||
            throw(RunnerError(:invalid_result, "report_published must be boolean"))
        owned = _runner_owned_bytes(report_bytes)
        report_published == !isempty(owned) || throw(
            RunnerError(
                :invalid_result,
                "single-request report presence disagrees with its bytes",
            ),
        )
        return new(Int(exit_code), report_published, owned)
    end
end
