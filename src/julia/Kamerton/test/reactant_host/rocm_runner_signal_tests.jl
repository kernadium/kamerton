# Host verification of rocm_runtests.jl's TERM -> KILL escalation and parent SIGTERM forwarding.

module RocmRunnerSignalHelpers
const _ROCM_RUNNER_PATH = normpath(joinpath(@__DIR__, "../reactant/rocm_runtests.jl"))
const _ROCM_RUNNER_SOURCE = read(_ROCM_RUNNER_PATH, String)

function _helper_source_slice(source::String)
    start_range = findfirst("const _ROCM_CHILD_TIMEOUT_SECONDS", source)
    end_range = findfirst("# Match the ordinary engine entry:", source)
    start_range === nothing && error("missing timeout constant in rocm_runtests.jl")
    end_range === nothing && error("missing launcher boundary in rocm_runtests.jl")
    return source[first(start_range):(first(end_range)-1)]
end

Base.include_string(
    @__MODULE__,
    _helper_source_slice(_ROCM_RUNNER_SOURCE),
    _ROCM_RUNNER_PATH,
)
end

function _force_cleanup_signal_test(parent::Base.Process, grandchild_pid::Int)
    grandchild_pid > 0 && ccall(:kill, Cint, (Cint, Cint), grandchild_pid, Base.SIGKILL)
    if !process_exited(parent)
        try
            kill(parent, Base.SIGKILL)
        catch error
            error isa Base.IOError || rethrow()
        end
        timedwait(() -> process_exited(parent), 2.0; pollint = 0.05)
    end
    if process_exited(parent)
        try
            wait(parent)
        catch error
            error isa Base.IOError || rethrow()
        end
    end
    return nothing
end

function _run_execv_sigterm_case(
    dir::String,
    helper_file::String,
    mode::String,
    ignore_term::Bool,
)
    pidfile = joinpath(dir, "grandchild_$(mode).pid")
    readyfile = joinpath(dir, "ready_$(mode)")
    supervisor_file = joinpath(dir, "supervisor_$(mode).jl")
    # Shell builtins publish PID and READY; exec preserves that PID and the signal disposition.
    child_script = (ignore_term ? "trap '' TERM\n" : "") * raw"""
        sleeper=$(command -p -v sleep) || exit 127
        printf '%s\n' "$$" > "$1" || exit 1
        : > "$2" || exit 1
        exec "$sleeper" 30
        """
    child = ["/bin/sh", "-c", child_script, "signal-control", pidfile, readyfile]
    write(
        supervisor_file,
        """
        include($(repr(helper_file)))
        _exec_rocm_supervisor(
            Cmd($(repr(child)));
            timeout_seconds = 60.0,
            grace_seconds = 0.2,
        )
        """,
    )
    diagnostics = joinpath(dir, "supervisor_$(mode).stderr")
    julia = `$(Base.julia_cmd()) --startup-file=no --history-file=no --threads=1 $supervisor_file`
    parent = run(
        pipeline(
            ignorestatus(addenv(julia, "PATH" => dir));
            stdout = devnull,
            stderr = diagnostics,
        );
        wait = false,
    )
    grandchild_pid = 0
    try
        ready = timedwait(
            () -> isfile(readyfile) || process_exited(parent),
            15.0;
            pollint = 0.05,
        )
        if ready !== :ok || !isfile(readyfile) || process_exited(parent)
            status = process_exited(parent) ? "exit $(parent.exitcode)" : "still running"
            error(
                "$(mode) supervisor failed before READY ($status): " *
                read(diagnostics, String),
            )
        end
        grandchild_pid = parse(Int, strip(read(pidfile, String)))
        kill(parent, Base.SIGTERM)
        parent_done = timedwait(() -> process_exited(parent), 10.0; pollint = 0.05)
        @test parent_done === :ok
        if parent_done === :ok
            wait(parent)
            @test parent.exitcode == 143
        end
        grandchild_dead =
            grandchild_pid > 0 ?
            timedwait(
                () -> ccall(:kill, Cint, (Cint, Cint), grandchild_pid, 0) != 0,
                5.0;
                pollint = 0.05,
            ) : :missing_pid
        @test grandchild_dead === :ok
    finally
        _force_cleanup_signal_test(parent, grandchild_pid)
    end
    return nothing
end

@testset "Should escalate SIGTERM to SIGKILL and forward parent SIGTERM when rocm_runtests supervises a child" begin
    # Given: rocm_runtests.jl's POSIX supervisor helpers for timeout escalation and parent SIGTERM forwarding
    @test occursin(
        "_exec_rocm_supervisor(command)",
        RocmRunnerSignalHelpers._ROCM_RUNNER_SOURCE,
    )
    # When: a SIGTERM-ignoring child runs under a short supervisor timeout
    stubborn_cmd =
        Cmd(["/bin/sh", "-c", raw"""trap '' TERM; exec "$(command -p -v sleep)" 30"""])
    timeout_argv = RocmRunnerSignalHelpers._rocm_supervisor_argv(
        stubborn_cmd;
        timeout_seconds = 0.3,
        grace_seconds = 0.2,
    )
    timeout_proc = run(
        pipeline(ignorestatus(Cmd(timeout_argv)); stdout = devnull, stderr = devnull);
        wait = true,
    )
    # Then: the supervisor escalates SIGTERM to SIGKILL and exits 124
    @test timeout_proc.exitcode == 124

    # Normal exit codes propagate unchanged
    for expected in (0, 7)
        proc = run(
            pipeline(
                ignorestatus(
                    Cmd(
                        RocmRunnerSignalHelpers._rocm_supervisor_argv(
                            Cmd(["/bin/sh", "-c", "exit $expected"]);
                            timeout_seconds = 5.0,
                            grace_seconds = 0.2,
                        ),
                    ),
                );
                stdout = devnull,
                stderr = devnull,
            );
            wait = true,
        )
        @test proc.exitcode == expected
    end

    # Verify Julia execv unblocks SIGTERM and forwards parent SIGTERM to normal and stubborn grandchildren
    mktempdir() do dir
        helper_file = joinpath(dir, "rocm_helpers.jl")
        write(
            helper_file,
            RocmRunnerSignalHelpers._helper_source_slice(
                RocmRunnerSignalHelpers._ROCM_RUNNER_SOURCE,
            ),
        )
        for (mode, ignore_term) in (("normal", false), ("stubborn", true))
            _run_execv_sigterm_case(dir, helper_file, mode, ignore_term)
        end
    end
end

@testset "Should select the release-coverage child timeout when code coverage is active" begin
    # Given: rocm_runtests.jl's development and release-coverage timeout helpers
    dev_timeout = RocmRunnerSignalHelpers._ROCM_CHILD_TIMEOUT_SECONDS
    release_timeout = RocmRunnerSignalHelpers._ROCM_RELEASE_COVERAGE_CHILD_TIMEOUT_SECONDS
    probe_cmd = Cmd(["/bin/sh", "-c", "exit 0"])

    # When: timeout selection runs for both modes directly and across subprocess flags
    @test dev_timeout == 1800.0
    @test release_timeout == 6000.0
    @test RocmRunnerSignalHelpers._rocm_child_timeout_seconds(false) == dev_timeout
    @test RocmRunnerSignalHelpers._rocm_child_timeout_seconds(true) == release_timeout
    default_argv = RocmRunnerSignalHelpers._rocm_supervisor_argv(probe_cmd)
    expected_default = RocmRunnerSignalHelpers._rocm_child_timeout_seconds(
        Base.JLOptions().code_coverage != 0,
    )
    @test default_argv[5] == string(round(Int, expected_default * 10.0))

    # Then: a child without --code-coverage selects the 30-minute ticks while
    # a child with --code-coverage=@<dir> selects the release-coverage ticks.
    mktempdir() do dir
        helper_file = joinpath(dir, "rocm_helpers.jl")
        write(
            helper_file,
            RocmRunnerSignalHelpers._helper_source_slice(
                RocmRunnerSignalHelpers._ROCM_RUNNER_SOURCE,
            ),
        )
        probe_script = """
        include($(repr(helper_file)))
        println(_rocm_supervisor_argv(Cmd(["/bin/sh", "-c", "exit 0"]))[5])
        """
        julia_exe = Base.julia_cmd().exec[1]
        plain_cmd = `$julia_exe --startup-file=no --history-file=no --threads=1 --code-coverage=none -e $probe_script`
        cov_dir = mkpath(joinpath(dir, "cov"))
        cov_cmd = `$julia_exe --startup-file=no --history-file=no --threads=1 --code-coverage=@$cov_dir -e $probe_script`
        @test strip(read(plain_cmd, String)) == string(round(Int, dev_timeout * 10.0))
        @test strip(read(cov_cmd, String)) == string(round(Int, release_timeout * 10.0))
    end
end
