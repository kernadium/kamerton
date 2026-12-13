function _ordinary_streams_child_command(script::String)
    project = dirname(Base.active_project()::String)
    return `$(Base.julia_cmd()) --startup-file=no --history-file=no --project=$project -e $script`
end

@testset "Should silence Julia, logger, and native streams when ordinary report-first work returns" begin
    # Given: a fresh process whose ordinary work writes to Julia stdout/stderr, @info/@warn, and C FDs 1/2.
    script = """
        import Logging, StyledStrings
        using Kamerton
        returned = Kamerton._runner_capture_ordinary_streams() do
            println("ordinary julia stdout chatter")
            println(stderr, "ordinary julia stderr chatter")
            @info "ordinary info chatter"
            @warn "ordinary warning chatter"
            ccall(:puts, Cint, (Cstring,), "ordinary native stdout chatter")
            message = "ordinary native stderr chatter\\n"
            ccall(:write, Cssize_t, (Cint, Cstring, Csize_t), 2, message, ncodeunits(message))
            return 0
        end
        exit(returned)
        """
    # When: the captured ordinary operation completes and returns normally.
    process = captured_test_process(_ordinary_streams_child_command(script))
    # Then: both protocol streams remain completely silent and the exit code is preserved.
    @test process.exit_code == 0
    @test isempty(process.stdout)
    @test isempty(process.stderr)
end

@testset "Should replay captured streams only to stderr when ordinary work throws an uncaught error" begin
    # Given: a fresh process whose ordinary work emits Julia, logger, and native chatter before crashing.
    script = """
        import Logging, StyledStrings
        using Kamerton
        try
            Kamerton._runner_capture_ordinary_streams() do
                println("crash julia stdout marker")
                println(stderr, "crash julia stderr marker")
                @info "crash info marker"
                @warn "crash warning marker"
                ccall(:puts, Cint, (Cstring,), "crash native stdout marker")
                message = "crash native stderr marker\\n"
                ccall(:write, Cssize_t, (Cint, Cstring, Csize_t), 2, message, ncodeunits(message))
                error("injected ordinary stream crash")
            end
        catch error
            showerror(stderr, error)
            println(stderr)
            exit(9)
        end
        """
    # When: the uncaught exception escapes the ordinary stream capture boundary.
    process = captured_test_process(_ordinary_streams_child_command(script))
    diagnostics = String(process.stderr)
    # Then: stdout stays empty while stderr preserves every captured line and the error message.
    @test process.exit_code == 9
    @test isempty(process.stdout)
    @test occursin("crash julia stdout marker", diagnostics)
    @test occursin("crash julia stderr marker", diagnostics)
    @test occursin("crash info marker", diagnostics)
    @test occursin("crash warning marker", diagnostics)
    @test occursin("crash native stdout marker", diagnostics)
    @test occursin("crash native stderr marker", diagnostics)
    @test occursin("injected ordinary stream crash", diagnostics)
end

@testset "Should keep ordinary process streams silent when _runner_ordinary_main publishes a report from a chattering executor" begin
    # Given: a real ordinary forward request staged on disk and an executor emitting stdout, @info/@warn, and C FD 2 chatter.
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mkpath(build)
    mktempdir(build) do directory
        request, _, _, inputs = runner_forward_fixture(loss = :mean_squared_error)
        request_path = stage_runner_process_inputs(directory, request, inputs)
        report_path = joinpath(directory, "out", "report.json")
        marker_path = joinpath(directory, "chattered.txt")
        script = """
            import Logging, StyledStrings
            using Kamerton
            struct ChatteringOrdinaryExecutor <: Kamerton.AbstractRunnerExecutor end
            Kamerton._runner_admit_forward_execution(
                ::ChatteringOrdinaryExecutor,
                execution::Kamerton.ExecutionConfiguration,
            ) = Kamerton._runner_admit_forward_execution(
                Kamerton._RunnerForwardExecutor(),
                execution,
            )
            function Kamerton._execute_runner_request(
                ::ChatteringOrdinaryExecutor,
                request::Kamerton.RunnerRequest,
                inputs::Tuple,
            )
                println("ordinary executor stdout chatter")
                @info "Reactant autotune cache inputs" record = "{}"
                @warn "platform warning chatter"
                message = "native xla stderr chatter\\n"
                ccall(:write, Cssize_t, (Cint, Cstring, Csize_t), 2, message, ncodeunits(message))
                write($(repr(marker_path)), "executed")
                return Kamerton._execute_runner_request(
                    Kamerton._RunnerForwardExecutor(),
                    request,
                    inputs,
                )
            end
            exit(
                Kamerton._runner_ordinary_main(
                    ["forward", "--request", $(repr(request_path)), "--report", $(repr(report_path))];
                    executor = ChatteringOrdinaryExecutor(),
                ),
            )
            """
        # When: _runner_ordinary_main dispatches, publishes the report, and returns normally.
        process = captured_test_process(_ordinary_streams_child_command(script))
        # Then: the executor ran, published the real report and outputs, and emitted nothing on stdout or stderr.
        @test process.exit_code == 0
        @test isempty(process.stdout)
        @test isempty(process.stderr)
        @test read(marker_path, String) == "executed"
        @test isfile(report_path)
    end
end
