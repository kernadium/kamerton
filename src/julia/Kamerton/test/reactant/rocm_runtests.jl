# Registered ROCm GPU entrypoint for the six-scenario Reactant + Enzyme-MLIR suite.
import Logging, StyledStrings
using Kamerton
isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../../src/runner/reactant/reactant_host.jl")
using .KamertonReactantHost

const _ROCM_CHILD_TIMEOUT_SECONDS = 1800.0
# The instrumented ROCm entry took 74m51s end to end, including 39m52s for
# trajectory. Allow 100 minutes for coverage (about one third extra).
const _ROCM_RELEASE_COVERAGE_CHILD_TIMEOUT_SECONDS = 6000.0
const _ROCM_CHILD_TERM_GRACE_SECONDS = 10.0
const _POSIX_SIG_SETMASK = Cint(2)

const _ROCM_SUPERVISOR_SCRIPT = """
timeout_ticks=\$1
grace_ticks=\$2
shift 2
clock_sleep=\$(command -p -v sleep) || { echo "supervisor: no system sleep" >&2; exit 127; }
"\$@" &
child=\$!
reap_child() {
    kill -TERM "\$child" 2>/dev/null || true
    i=0
    while kill -0 "\$child" 2>/dev/null && [ "\$i" -lt "\$grace_ticks" ]; do
        "\$clock_sleep" 0.1
        i=\$((i + 1))
    done
    if kill -0 "\$child" 2>/dev/null; then
        kill -KILL "\$child" 2>/dev/null || true
    fi
    wait "\$child" 2>/dev/null || true
}
trap "reap_child; exit 143" TERM INT
ticks=0
while kill -0 "\$child" 2>/dev/null; do
    if [ "\$ticks" -ge "\$timeout_ticks" ]; then
        reap_child
        echo "rocm_runtests.jl child timed out" >&2
        exit 124
    fi
    "\$clock_sleep" 0.1
    ticks=\$((ticks + 1))
done
wait "\$child"
"""

function _require_rocm_backend(env)
    backend = get(env, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", nothing)
    backend == "rocm" || error(
        "rocm_runtests.jl requires KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND=rocm (got $(repr(backend)))",
    )
    return backend
end

"""
Select the supervised ROCm child timeout: standard runs keep the 30-minute
ceiling, while `--code-coverage` runs include the four ordinary ROCm comparison
groups and use the larger release-coverage budget.
"""
function _rocm_child_timeout_seconds(
    coverage_enabled::Bool = Base.JLOptions().code_coverage != 0,
)
    return coverage_enabled ? _ROCM_RELEASE_COVERAGE_CHILD_TIMEOUT_SECONDS :
           _ROCM_CHILD_TIMEOUT_SECONDS
end

"""
Build the POSIX `/bin/sh` supervisor argv that runs `child_cmd` with bounded
timeout (`SIGTERM` -> `grace_seconds` -> `SIGKILL`, exit 124) and forwards
parent `SIGTERM`/`SIGINT` without re-entering Julia's signal-listener thread.
"""
function _rocm_supervisor_argv(
    child_cmd::Cmd;
    timeout_seconds::Real = _rocm_child_timeout_seconds(),
    grace_seconds::Real = _ROCM_CHILD_TERM_GRACE_SECONDS,
)
    timeout_ticks = max(1, round(Int, Float64(timeout_seconds) * 10.0))
    grace_ticks = max(1, round(Int, Float64(grace_seconds) * 10.0))
    argv = String[
        "/bin/sh",
        "-c",
        _ROCM_SUPERVISOR_SCRIPT,
        "rocm_supervisor",
        string(timeout_ticks),
        string(grace_ticks),
    ]
    if child_cmd.env !== nothing
        push!(argv, "/usr/bin/env", "-i")
        append!(argv, child_cmd.env)
    end
    append!(argv, child_cmd.exec)
    return argv
end

"""
Reset the process signal mask (Julia blocks `SIGTERM` for its signal-listener
thread, and `execv` inherits the mask) and replace the launcher process with
the POSIX supervisor.
"""
function _exec_rocm_supervisor(
    child_cmd::Cmd;
    timeout_seconds::Real = _rocm_child_timeout_seconds(),
    grace_seconds::Real = _ROCM_CHILD_TERM_GRACE_SECONDS,
)
    argv = _rocm_supervisor_argv(child_cmd; timeout_seconds, grace_seconds)
    flush(stdout)
    flush(stderr)
    mask = Vector{UInt8}(undef, 128)
    ccall(:sigemptyset, Cint, (Ptr{Cvoid},), mask)
    ccall(
        :pthread_sigmask,
        Cint,
        (Cint, Ptr{Cvoid}, Ptr{Cvoid}),
        _POSIX_SIG_SETMASK,
        mask,
        C_NULL,
    )
    GC.@preserve argv begin
        ptrs = Ptr{UInt8}[pointer(arg) for arg in argv]
        push!(ptrs, C_NULL)
        ccall(:execv, Cint, (Cstring, Ptr{Ptr{UInt8}}), argv[1], ptrs)
    end
    error("execv failed for rocm_runtests.jl supervisor with errno=$(Libc.errno())")
end

# Match the ordinary engine entry: only the isolated runtime child owns ROCm loader settings.
if abspath(PROGRAM_FILE) == (@__FILE__)
    _require_rocm_backend(ENV)
    script = "append!(ARGS, " * repr(ARGS) * "); include(" * repr(@__FILE__) * ")"
    command = KamertonReactantHost._reactant_probe_command(script, "rocm")
    _exec_rocm_supervisor(command)
end

_require_rocm_backend(ENV)

using Reactant
using Test

include("../test_support.jl")

const REACTANT_EXTENSION = Base.get_extension(Kamerton, :KamertonReactantExt)
REACTANT_EXTENSION !== nothing || error("KamertonReactantExt extension failed to load")

Reactant.set_default_backend("rocm")

include("../runner/session/runner_native_session_test_support.jl")

@testset "Should compile and execute under conformance replay when an untuned ROCm chip runs at level zero" begin
    # Given: a ROCm route and a matrix size above the GEMM rewrite threshold.
    route = REACTANT_EXTENSION._reactant_rocm_autotune_route()
    rocm_backend = REACTANT_EXTENSION.ReactantComputeBackend("rocm")
    left_operand = Reactant.to_rarray(fill(Core.BFloat16(1.0f0), 16, 16))
    right_operand = Reactant.to_rarray(fill(Float32(1.0f0), 16, 16))
    gemm_step = Kamerton.backend_compile_step(
        rocm_backend,
        (left, right) ->
            Core.BFloat16.(Kamerton.compute_linear_f32(rocm_backend, left, right)),
    )

    # When: matrix multiplication compiles and runs in conformance replay.
    debug_options, execution =
        KamertonReactantHost._with_reactant_autotune_phase(:conformance) do
            (
                REACTANT_EXTENSION._reactant_autotune_debug_options(),
                gemm_step(left_operand, right_operand),
            )
        end

    # Then: READ mode stays on, completeness follows level > 0, and product matches.
    cache_modes = Reactant.Proto.xla.var"DebugOptions.AutotuneCacheMode"
    cache_mode = debug_options.xla_gpu_experimental_autotune_cache_mode
    @test cache_mode == cache_modes.AUTOTUNE_CACHE_MODE_READ
    @test debug_options.xla_gpu_require_complete_aot_autotune_results == (route.level > 0)
    @test Array(execution) == fill(Core.BFloat16(16.0f0), 16, 16)
end

include("graph/prediction_owner_tests.jl")
include("graph/training_owner_tests.jl")

@testset "Should match unrolled parity and emit single-step provenance when Reactant ROCm cyclic train session wraps and finishes early" begin
    # Given: the declared ROCm Reactant route and its real native training products executor.
    # When: cyclic --session train runs K=2 pairs across RUN(1)+RUN(3) then early FINISH (< 10).
    # Then: exact published files, final state bytes, loss, and pair-1 provenance match unrolled 4-step train.
    assert_reactant_cyclic_training_session(
        KamertonReactantHost._RunnerReactantExecutor,
        REACTANT_EXTENSION,
        "reactant_project_owned_optimizer",
    )
end

include("ordinary/release_coverage.jl")
run_ordinary_rocm_release_coverage()
include("../calibrated/calibrated_reactant_tests.jl")
include("../port_operation_ambiguity_tests.jl")
