@testset "Should preserve cyclic position across RUN chunks when OpenBLAS uses three distinct inputs, bf16=$bf16" for bf16 in
                                                                                                                      (
    false,
    true,
)
    # Given: seven forwards on K=3; restarting any chunk changes the final input.
    request, configuration, _, inputs = runner_forward_sequence_fixture(;
        count = 7,
        values = (0.25f0, -0.5f0, -0.75f0),
        bf16,
    )
    sources = Kamerton._runner_forward_sequence_sources(configuration, request, inputs)
    operation = Kamerton._runner_prepare_forward_session(
        Kamerton._RunnerForwardExecutor(),
        request,
        configuration,
        sources,
    )
    ordinary = runner_forward_execute(request, inputs)
    # When: the same ordinary work is partitioned into unequal protocol RUN prefixes.
    completed = [operation.run(count) for count in (1, 2, 1, 3)]
    result = operation.finish()
    # Then: every prefix is actual cumulative work and final ordinary bytes are unchanged.
    @test completed == [1, 3, 4, 7]
    @test result.exit_code == ordinary.exit_code == 0
    @test result.report_bytes == ordinary.report_bytes
    @test only(result.outputs).bytes == only(ordinary.outputs).bytes
end

@testset "Should preserve one-shot bounds when forward controls declare count=$count" for count in
                                                                                          (
    4096,
    4097,
    2147483647,
    2147483648,
)
    # Given: the same bounded two-input fixture with only its canonical count changed.
    request, configuration, _, artifacts = runner_forward_sequence_fixture(; count)
    control = only(
        artifact for
        artifact in artifacts if artifact.reference.name == "forward_sequence_control"
    )
    # When: ordinary and shipping session preflight consume the exact same authenticated control bytes.
    # Then: only the session preflight admits the 2^31-1 safety bound; neither doorway executes it.
    mktempdir() do directory
        path = joinpath(directory, control.reference.path)
        mkpath(dirname(path))
        write(path, control.bytes)
        if count <= 4096
            @test Kamerton._runner_forward_sequence_count(request, control) == count
            role, loaded = Kamerton._runner_read_sequence_control(
                request,
                configuration,
                directory,
                nothing,
            )
            @test role == "forward_sequence_control" && loaded.bytes == control.bytes
        else
            @test_throws ConfigurationError Kamerton._runner_forward_sequence_count(
                request,
                control,
            )
            @test_throws ConfigurationError Kamerton._runner_read_sequence_control(
                request,
                configuration,
                directory,
                nothing,
            )
        end
        if count <= 2147483647
            role, loaded = Kamerton._runner_read_sequence_control(
                request,
                configuration,
                directory,
                count,
            )
            @test role == "forward_sequence_control" && loaded.bytes == control.bytes
            decoded =
                Kamerton._runner_session_sources(request, configuration, artifacts, count)
            @test decoded.forward_count == count && length(decoded.inputs) == 2
        else
            @test_throws ConfigurationError Kamerton._runner_read_sequence_control(
                request,
                configuration,
                directory,
                count,
            )
        end
    end
end

function session_test_source_binding(directory, tree; mutate = identity)
    carrier = merge(
        Kamerton._runner_consumed_versions(),
        Dict{String,Any}(
            "source_commit" => nothing,
            "source_tree" => tree,
            "source_object_format" => "sha1",
            "source_input_paths" => ["src/julia/Kamerton/Project.toml"],
        ),
    )
    bytes = Kamerton._canonical_json(mutate(carrier))
    write(joinpath(directory, "source-binding.json"), bytes)
    reference = Kamerton._canonical_json(
        Dict{String,Any}(
            "path" => "source-binding.json",
            "byte_count" => length(bytes),
            "sha256" => bytes2hex(Kamerton.sha256(bytes)),
        ),
    )
    return String(reference)
end

@testset "Should reject source custody when an authenticated carrier differs [$case_id]" for (
    case_id,
    field,
    changed,
) in (
    ("tree", "source_tree", repeat("18", 20)),
    ("commit", "source_commit", repeat("19", 20)),
    ("object-format", "source_object_format", "sha256"),
    ("missing-inputs", "source_input_paths", String[]),
    ("semantic-version", "protocol_versions", Dict("engine" => "999.0")),
    ("file-format-version", "file_format_versions", Dict("tensor_pack" => "999.0")),
    ("spec-version", "spec_versions", Dict("graph" => "999.0")),
)
    # Given: a correctly hashed carrier with one field different from its consumed context.
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        tree = repeat("17", 20)
        reference = session_test_source_binding(
            directory,
            tree;
            mutate = carrier -> begin
                carrier[field] = changed
                carrier
            end,
        )
        # When: source admission checks the complete carrier rather than echoing caller JSON.
        # Then: a valid file digest cannot bless different source identity or missing input custody.
        withenv(
            "KAMERTON_SOURCE_COMMIT" => nothing,
            "KAMERTON_SOURCE_TREE" => tree,
            "KAMERTON_SOURCE_BINDING_REFERENCE" => reference,
        ) do
            failure = try
                Kamerton._runner_session_source(directory)
                nothing
            catch error
                error
            end
            @test failure isa RunnerError
            @test failure.code === :input_digest_mismatch
        end
    end
end

@testset "Should authenticate source bytes before inspecting context when consumed reference fails [$case_id]" for case_id in
                                                                                                                   (
    "wrong-basename",
    "truncated-bytes",
    "wrong-digest",
)
    # Given: a source file whose semantic tree is wrong and whose reference/file is also invalid.
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        tree = repeat("17", 20)
        reference = session_test_source_binding(directory, repeat("18", 20))
        fields = Dict(Kamerton._parse_json(Vector{UInt8}(codeunits(reference))).members)
        if case_id == "wrong-basename"
            fields["path"] = "other.json"
        elseif case_id == "truncated-bytes"
            write(joinpath(directory, "source-binding.json"), "{")
        else
            fields["sha256"] = repeat("0", 64)
        end
        reference = String(Kamerton._canonical_json(fields))
        # When: the complete public source doorway checks both phases under its existing catch.
        withenv(
            "KAMERTON_SOURCE_COMMIT" => nothing,
            "KAMERTON_SOURCE_TREE" => tree,
            "KAMERTON_SOURCE_BINDING_REFERENCE" => reference,
        ) do
            failure =
                captured_test_failure(() -> Kamerton._runner_session_source(directory))
            # Then: physical reference/byte authentication wins over the known semantic mismatch.
            @test failure isa RunnerError
            @test failure.code === :input_digest_mismatch
            expected =
                case_id == "wrong-basename" ? "session source carrier basename differs" :
                "session source carrier identity differs"
            @test occursin("session source admission failed:", sprint(showerror, failure))
            @test occursin(expected, sprint(showerror, failure))
            @test !occursin("differs from consumed source", sprint(showerror, failure))
        end
    end
end

function run_cpu_forward_session_fixture(
    on_result,
    request,
    artifacts,
    extra_commands...;
    work_limit,
    prepare = Kamerton._runner_prepare_session,
)
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    return mktempdir(build) do directory
        for artifact in artifacts
            write(joinpath(directory, artifact.reference.path), artifact.bytes)
        end
        tree = repeat("17", 20)
        reference = session_test_source_binding(directory, tree)
        opening = Dict{String,Any}(
            "kind" => "open",
            "request" =>
                Kamerton._parse_json(Kamerton._runner_bytes(request.canonical_json)),
            "sequence" => 0,
            "session_id" => repeat("a", 32),
            "session_work_limit" => work_limit,
        )
        input, output = runner_session_test_stream(opening, extra_commands...), IOBuffer()
        exit_code = withenv(
            "KAMERTON_SOURCE_COMMIT" => nothing,
            "KAMERTON_SOURCE_TREE" => tree,
            "KAMERTON_SOURCE_BINDING_REFERENCE" => reference,
        ) do
            cd(directory) do
                Kamerton._runner_session_main(
                    ["forward", "--session", "--report", "out/report.json"];
                    executor = Kamerton._RunnerForwardExecutor(),
                    input,
                    output,
                    prepare,
                )
            end
        end
        return on_result(directory, exit_code, output)
    end
end

@testset "Should publish the actual prefix when the CPU session declares maximum=$declared" for (
    declared,
    chunks,
) in (
    (3, (1, 2)),
    (7, (1, 1)),
    (2147483647, (1, 1)),
)
    # Given: bounded ordinary inputs and an OPEN whose maximum never sizes execution storage.
    request, _, _, artifacts = runner_forward_sequence_fixture(count = declared)
    commands = (
        (
            runner_session_test_command("run", index; work_count = count) for
            (index, count) in enumerate(chunks)
        )...,
        runner_session_test_command("finish", length(chunks) + 1),
    )
    # When: the actual common adapter admits, executes, and commits the ordinary report last.
    run_cpu_forward_session_fixture(
        request,
        artifacts,
        commands...;
        work_limit = declared,
    ) do directory, exit_code, output
        if exit_code != 0
            println(
                stderr,
                "FAILED_SESSION_REPORT ",
                read(joinpath(directory, "out/report.json"), String),
            )
        end
        seekstart(output)
        responses = [
            Dict(
                Kamerton._runner_session_object(
                    Kamerton._runner_session_read_frame(output),
                ).members,
            ) for _ = 1:(length(chunks)+2)
        ]
        actual_request, _, _, actual_artifacts =
            runner_forward_sequence_fixture(count = sum(chunks))
        ordinary = runner_forward_execute(actual_request, actual_artifacts)
        report_bytes = read(joinpath(directory, "out/report.json"), String)
        # Then: READY binds the original request and FINISHED authenticates the real committed report.
        @test exit_code == 0
        @test [response["kind"] for response in responses] == ["ready", "completed", "completed", "finished"]
        @test responses[1]["initial_request_sha256"] == request.sha256
        @test responses[1]["session_work_limit"] == declared
        @test responses[end]["completed_total_work"] == sum(chunks)
        @test responses[3]["completed_total_work"] == sum(chunks)
        @test read(joinpath(directory, only(request.expected_outputs).path), String) ==
              only(ordinary.outputs).bytes
        if declared == sum(chunks)
            @test report_bytes == ordinary.report_bytes
        end
        report_document = Dict(Kamerton._parse_json(codeunits(report_bytes)).members)
        @test report_document["request_sha256"] == request.sha256
        report = Dict(responses[4]["report"].members)
        @test report["sha256"] == bytes2hex(Kamerton.sha256(codeunits(report_bytes)))
        @test eof(output)
    end
end

@testset "Should emit no READY or output when native preparation fails during OPEN" begin
    # Given: real ordinary inputs and a source-bound OPEN whose compiler doorway fails.
    request, _, _, artifacts =
        runner_forward_sequence_fixture(count = 1, values = (0.25f0,))
    calls = Ref(0)
    function prepare_failure(args...)
        calls[] += 1
        throw(
            EngineError(
                :prediction_execution_failed,
                "planted compile preparation failure",
            ),
        )
    end
    # When: the actual shared doorway fails before its prepared operation can return.
    run_cpu_forward_session_fixture(
        request,
        artifacts;
        work_limit = 1,
        prepare = prepare_failure,
    ) do directory, exit_code, output
        # Then: no false READY/FINISHED frame or tensor crosses the protocol/publication boundary.
        @test exit_code == 1
        @test calls[] == 1
        @test isempty(take!(output))
        @test !isfile(joinpath(directory, only(request.expected_outputs).path))
        @test occursin(
            "planted compile preparation failure",
            read(joinpath(directory, "out/report.json"), String),
        )
    end
end
