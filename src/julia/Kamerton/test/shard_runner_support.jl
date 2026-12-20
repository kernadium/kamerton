function _requested_test_shard(arguments::Vector{String}, shard_count::Int)
    for argument in arguments
        if startswith(argument, "--shard=")
            shard = parse(Int, split(argument, '='; limit = 2)[2])
            0 <= shard <= shard_count || error("Invalid test shard: $shard")
            return shard
        end
    end
    if Base.JLOptions().code_coverage != 0 ||
       get(ENV, "KAMERTON_JULIA_TEST_SHARDS", "") == "1"
        return 0
    end
    return nothing
end

function _parse_test_shard_summary_counts(headers, values)
    length(headers) == length(values) || return nothing
    "Total" in headers || return nothing
    counts = Dict{String,Int}(
        "Pass" => 0,
        "Fail" => 0,
        "Error" => 0,
        "Broken" => 0,
        "Total" => 0,
    )
    for (column, value) in zip(headers, values)
        column == "Time" && continue
        haskey(counts, column) || return nothing
        parsed = tryparse(Int, value)
        (parsed === nothing || parsed < 0) && return nothing
        counts[column] = parsed
    end
    summed = counts["Pass"] + counts["Fail"] + counts["Error"] + counts["Broken"]
    summed == counts["Total"] && counts["Total"] > 0 || return nothing
    return counts
end

function _parse_test_shard_summary(output::String, expected_suite::String)
    lines = split(output, '\n')
    header_index = findlast(line -> occursin("Test Summary:", line), lines)
    header_index === nothing && return nothing
    header_index >= length(lines) && return nothing
    header_parts = split(lines[header_index], '|'; limit = 2)
    row_parts = split(lines[header_index+1], '|'; limit = 2)
    length(header_parts) == 2 && length(row_parts) == 2 || return nothing
    strip(row_parts[1]) == expected_suite || return nothing
    return _parse_test_shard_summary_counts(
        split(strip(header_parts[2])),
        split(strip(row_parts[2])),
    )
end

function _run_test_shard(
    entry_path::String,
    shard_index::Int;
    extra_args::Vector{String} = String[],
)
    executable = Base.julia_cmd().exec
    project = Base.active_project()
    command = addenv(
        Cmd([
            executable...,
            "--history-file=no",
            "--threads=1",
            "--project=$project",
            entry_path,
            "--shard=$shard_index",
            extra_args...,
        ]),
        "OPENBLAS_NUM_THREADS" => "1",
        "JULIA_NUM_THREADS" => "1",
    )
    buffer = IOBuffer()
    process = run(pipeline(ignorestatus(command); stdout = buffer, stderr = buffer))
    return (;
        shard = shard_index,
        exitcode = process.exitcode,
        output = String(take!(buffer)),
    )
end

function _run_test_shards(
    entry_path::String,
    suite_name::String,
    shard_count::Int;
    extra_args::Vector{String} = String[],
)
    started = time()
    results = Vector{Any}(undef, shard_count)
    @sync for shard_index = 1:shard_count
        @async results[shard_index] =
            _run_test_shard(entry_path, shard_index; extra_args = extra_args)
    end
    elapsed = round(time() - started; digits = 1)
    passed = 0
    failed = 0
    errored = 0
    broken = 0
    total = 0
    failures = Int[]
    for result in results
        summary = _parse_test_shard_summary(result.output, suite_name)
        ok =
            result.exitcode == 0 &&
            summary !== nothing &&
            summary["Fail"] == 0 &&
            summary["Error"] == 0 &&
            summary["Total"] > 0
        if !ok
            push!(failures, result.shard)
            println(stderr, "=== Test shard $(result.shard) failed ===")
            println(stderr, result.output)
            continue
        end
        passed += summary["Pass"]
        failed += summary["Fail"]
        errored += summary["Error"]
        broken += summary["Broken"]
        total += summary["Total"]
    end
    isempty(failures) || error("Test shards failed: $(join(failures, ", "))")
    println("Test Summary: | Pass  Broken  Total  Time")
    println("$suite_name | $passed  $broken  $total  $(elapsed)s")
    return nothing
end
