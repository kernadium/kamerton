import Logging, StyledStrings
using Kamerton
isdefined(@__MODULE__, :KamertonReactantHost) ||
    include("../../src/runner/reactant/reactant_host.jl")
using .KamertonReactantHost

# Match the ordinary engine entry: only the isolated runtime child owns loader settings.
# include in the child does not re-enter this PROGRAM_FILE-only launcher.
if abspath(PROGRAM_FILE) == (@__FILE__)
    backend = get(ENV, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", "cpu")
    script = "append!(ARGS, " * repr(ARGS) * "); include(" * repr(@__FILE__) * ")"
    command = KamertonReactantHost._reactant_probe_command(script, backend)
    exit(KamertonReactantHost._reactant_child_exitcode(run(ignorestatus(command))))
end

using Reactant
using Test

# Focused acceptance of this registered launcher's nested, stderr-discarding path.
controls = filter(argument -> startswith(argument, "--deprecation-control="), ARGS)
if !isempty(controls)
    length(controls) == 1 || error("duplicate deprecation control")
    control = only(controls)
    control in ("--deprecation-control=clean", "--deprecation-control=plant-own") ||
        error("unknown deprecation control")
    script = "using Kamerton; using Reactant; "
    if control == "--deprecation-control=plant-own"
        script *= "f(data::Tuple{<:Reactant.RArray,Vararg{<:Reactant.RArray}})=nothing; "
    end
    script *= "println(\"REGISTERED_NESTED_GUARD_CONTROL\")"
    command = KamertonReactantHost._reactant_probe_command(script, "cpu")
    process = run(ignorestatus(pipeline(command; stderr = devnull)))
    exit(KamertonReactantHost._reactant_child_exitcode(process))
end

include("../test_support.jl")

const REACTANT_EXTENSION = Base.get_extension(Kamerton, :KamertonReactantExt)

# This entry exercises the pinned CPU client; the ROCm tests have their own entry.
include("graph/prediction_cpu_refusal_tests.jl")
const REACTANT_OPTIMIZER_TEST_BACKEND =
    get(ENV, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", "cpu")
REACTANT_OPTIMIZER_TEST_BACKEND == "cpu" || error("use rocm_runtests.jl for the ROCm route")
Reactant.set_default_backend("cpu")

include("../runner/session/runner_native_session_test_support.jl")

@testset "Should match unrolled parity and emit single-step provenance when Reactant CPU cyclic train session wraps and finishes early" begin
    # Given: the declared CPU Reactant route and its real native training products executor.
    # When: cyclic --session train runs K=2 pairs across RUN(1)+RUN(3) then early FINISH (< 10).
    # Then: exact published files, final state bytes, loss, and pair-1 provenance match unrolled 4-step train.
    assert_reactant_cyclic_training_session(
        KamertonReactantHost._RunnerReactantExecutor,
        REACTANT_EXTENSION,
        "reactant_project_owned_cpu_optimizer",
    )
end

function captured_failure(action)
    return try
        action()
        nothing
    catch error
        error
    end
end

function julia_child(script::String)
    return `$(Base.julia_cmd()) --startup-file=no --history-file=no --depwarn=error -e $script`
end

@testset "Should observe the selected runtime when the Reactant extension is available" begin
    # Given: the separately pinned Reactant extension environment
    @test REACTANT_EXTENSION !== nothing
    @test VERSION == v"1.13.4"

    # When: the runtime probe executes on the selected, non-substitutable backend
    backend = get(ENV, "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND", "cpu")
    observation = observe_reactant_runtime(backend)

    # Then: the local observation records the exact non-substituted route
    @test observation.requested_backend_id == backend
    @test observation.observed_backend_id == backend
    @test observation.reactant_version == v"0.2.312"
    @test observation.addressable_device_count > 0
end

@testset "Should return typed refusal when the Reactant probe child fails" begin
    # Given: one child that exits unsuccessfully without a runtime record
    command = julia_child("exit(7)")

    # When: the bounded probe runner reaps the failed child
    failure = captured_failure(() -> REACTANT_EXTENSION._run_probe(command))

    # Then: process failure is a stable capability refusal
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_probe_failed"
end

@testset "Should return typed refusal when the Reactant probe child times out" begin
    # Given: one child whose work exceeds the deliberately short test deadline
    command = julia_child("sleep(10)")

    # When: the bounded runner terminates and reaps it
    failure = captured_failure(
        () -> REACTANT_EXTENSION._run_probe(command; timeout_seconds = 0.05),
    )

    # Then: timeout is distinct from ordinary process failure
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_probe_timed_out"
end

@testset "Should return typed refusal when Reactant probe output exceeds its bound" begin
    # Given: one child that produces more bytes than the test capture limit
    command = julia_child("print(repeat(\"x\", 128))")

    # When: the runner drains but does not retain unbounded output
    failure = captured_failure(
        () -> REACTANT_EXTENSION._run_probe(command; output_byte_limit = 32),
    )

    # Then: output growth is rejected by its stable capability reason
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_probe_output_exceeded"
end

@testset "Should return typed refusal when the Reactant probe cannot spawn" begin
    # Given: one absolute executable path that cannot exist
    command = Cmd(["/kamerton/not-a-real-reactant-probe"])

    # When: process construction fails before any runtime observation
    failure = captured_failure(() -> REACTANT_EXTENSION._run_probe(command))

    # Then: spawn failure is mapped instead of leaking a host exception
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_probe_spawn_failed"
end

@testset "Should reject invalid Reactant probe records when parsing executes [$case_id]" for (
    case_id,
    payload,
) in (
    ("missing-record", "unrelated output\n"),
    (
        "multiple-records",
        "KAMERTON_REACTANT_RUNTIME_V1\tcpu\t0.2.290\t1\n" *
        "KAMERTON_REACTANT_RUNTIME_V1\tcpu\t0.2.290\t1\n",
    ),
    ("wrong-field-count", "KAMERTON_REACTANT_RUNTIME_V1\tcpu\t0.2.290\n"),
    ("invalid-version", "KAMERTON_REACTANT_RUNTIME_V1\tcpu\tnot-a-version\t1\n"),
    ("invalid-device-count", "KAMERTON_REACTANT_RUNTIME_V1\tcpu\t0.2.290\tnone\n"),
)
    # Given: one malformed or ambiguous child record

    # When: the closed parser attempts to materialize it
    failure = captured_failure(() -> REACTANT_EXTENSION._probe_record(payload))

    # Then: malformed output never becomes a runtime observation
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_probe_record_invalid"
end

@testset "Should refuse an unusable runtime when Reactant observation materializes [$case_id]" for (
    case_id,
    payload,
    reason,
) in (
    (
        "substituted-backend",
        "KAMERTON_REACTANT_RUNTIME_V1\trocm\t0.2.290\t1\n",
        "reactant_backend_substituted",
    ),
    (
        "zero-devices",
        "KAMERTON_REACTANT_RUNTIME_V1\tcpu\t0.2.290\t0\n",
        "reactant_device_unavailable",
    ),
)
    # Given: a well-formed record with a substituted backend or an empty device set

    # When: the observation boundary checks requested identity and the device denominator
    failure =
        captured_failure(() -> REACTANT_EXTENSION._observation_from_payload("cpu", payload))

    # Then: both records retain their exact typed refusal rather than a runnable observation
    @test failure isa CapabilityRefused
    @test failure.message == reason
end

# First identity: only shared contracts and actual Reactant implementation.
include("../optimizer/optimizer_test_support.jl")
include("../initialization/case_test_support.jl")
include("graph/cpu_reset_storage_tests.jl")
include("native_phase_ingress_tests.jl")
include("canonical/test_support.jl")
include("../calibrated/calibrated_reactant_tests.jl")
include("graph/prediction_preserved_args_tests.jl")
include("graph/compiled_program_memory_tests.jl")

include("../port_operation_ambiguity_tests.jl")

@testset "Should report the loaded CPU Reactant native library path and digest when CPU capability evidence is observed" begin
    # Given: the live CPU Reactant backend and an allocated Reactant CPU tensor.
    client = Reactant.XLA.default_backend()
    probe = Reactant.to_rarray(Float32[1.5f0])

    # When: the extension authenticates the loaded CPU runtime library and builds target_join.
    runtime_path = REACTANT_EXTENSION._reactant_cpu_runtime_library_path()
    observation = REACTANT_EXTENSION._reactant_executed_target_observation(
        probe,
        client,
        "cpu",
        KamertonReactantHost._runner_reactant_cpu_target_join;
        compute_cpu_sha256 = true,
    )
    unhashed_observation = REACTANT_EXTENSION._reactant_executed_target_observation(
        probe,
        client,
        "cpu",
        KamertonReactantHost._runner_reactant_cpu_target_join,
    )
    owned_capability =
        (; cpu_target_record = KamertonReactantHost._runner_reactant_cpu_target_record)
    join = REACTANT_EXTENSION._reactant_capability_target_join(
        Kamerton,
        observation,
        owned_capability,
    )
    missing_digest_failure = captured_failure(
        () -> REACTANT_EXTENSION._reactant_capability_target_join(
            Kamerton,
            unhashed_observation,
            owned_capability,
        ),
    )
    expected_sha256 = bytes2hex(open(Kamerton.sha256, runtime_path))
    parsed = Kamerton._parse_json(Kamerton._canonical_json(join))
    target = (scheme = observation.scheme, value = observation.value)

    # Then: runtime_path matches the loaded libReactantExtra in Libdl.dllist() and authenticates.
    @test isabspath(runtime_path) && !islink(runtime_path) && isfile(runtime_path)
    @test occursin(r"^libReactantExtra\.so(?:\.[0-9]+)*$", basename(runtime_path))
    @test realpath(runtime_path) == realpath(Reactant.Reactant_jll.libReactantExtra)
    @test any(
        loaded -> isfile(loaded) && realpath(loaded) == realpath(runtime_path),
        Reactant.Libdl.dllist(),
    )
    @test observation.runtime_path == runtime_path
    @test observation.runtime_sha256 == expected_sha256
    @test join["runtime_path"] == runtime_path
    @test join["runtime_sha256"] == expected_sha256
    @test missing_digest_failure isa CapabilityRefused
    @test missing_digest_failure.message == "target_identity_not_observed"
    @test KamertonReactantHost._runner_require_reactant_target_join(parsed, target) ===
          nothing
end

@testset "Should match mapped descriptor digest for unchanged library and refuse when pathname is replaced [$mode]" for mode in
                                                                                                                        (
    "unlink-replace",
    "hardlink-replace",
)
    # Given: a temporary shared library A loaded with dlopen at a valid libReactantExtra.so path.
    source_so = realpath(joinpath(Sys.BINDIR, "..", "lib", "julia", "libccalltest.so"))
    bytes_a = read(source_so)
    expected_a_sha256 = bytes2hex(Kamerton.sha256(bytes_a))
    mktempdir() do directory
        lib_path = joinpath(directory, "libReactantExtra.so")
        write(lib_path, bytes_a)
        handle = Reactant.Libdl.dlopen(
            lib_path,
            Reactant.Libdl.RTLD_LOCAL | Reactant.Libdl.RTLD_NOW,
        )
        try
            # When: library A is unchanged on disk, then atomically replaced by distinct file B.
            unchanged = REACTANT_EXTENSION._reactant_cpu_runtime_library_observation(;
                loaded_paths = Reactant.Libdl.dllist(),
                declared_path = lib_path,
                runtime_handle = handle,
                compute_sha256 = true,
            )
            if mode == "hardlink-replace"
                hardlink(lib_path, joinpath(directory, "keep_alive_a.so"))
            end
            replacement = joinpath(directory, "replacement_b.tmp")
            write(replacement, vcat(bytes_a, Vector{UInt8}(codeunits("library-B"))))
            mv(replacement, lib_path; force = true)
            replaced_hash_failure = captured_failure(
                () -> REACTANT_EXTENSION._reactant_cpu_runtime_library_observation(;
                    loaded_paths = Reactant.Libdl.dllist(),
                    declared_path = lib_path,
                    runtime_handle = handle,
                    compute_sha256 = true,
                ),
            )
            replaced_path_failure = captured_failure(
                () -> REACTANT_EXTENSION._reactant_cpu_runtime_library_observation(;
                    loaded_paths = Reactant.Libdl.dllist(),
                    declared_path = lib_path,
                    runtime_handle = handle,
                    compute_sha256 = false,
                ),
            )

            # Then: unchanged A authenticates with A's mapped fd digest; replacing path with B refuses even though dlpath still matches.
            @test unchanged.runtime_path == lib_path
            @test unchanged.runtime_sha256 == expected_a_sha256
            @test Reactant.Libdl.dlpath(handle) == lib_path
            @test replaced_hash_failure isa CapabilityRefused
            @test replaced_hash_failure.message == "target_identity_not_observed"
            @test replaced_path_failure isa CapabilityRefused
            @test replaced_path_failure.message == "target_identity_not_observed"
        finally
            Reactant.Libdl.dlclose(handle)
        end
    end
end

@testset "Should refuse CPU runtime library observation when the loaded library is missing or mismatched [$case_id]" for (
    case_id,
    make_args,
) in (
    (
        "null-handle",
        (live_path, decoy) -> (
            [live_path],
            live_path,
            C_NULL,
            _ -> live_path,
            Base.pkgversion(Reactant.Reactant_jll),
        ),
    ),
    (
        "wrong-version",
        (live_path, decoy) ->
            ([live_path], live_path, Ptr{Cvoid}(1), _ -> live_path, v"0.0.1"),
    ),
    (
        "dlpath-error",
        (live_path, decoy) -> (
            [live_path],
            live_path,
            Ptr{Cvoid}(1),
            _ -> error("dlpath failed"),
            Base.pkgversion(Reactant.Reactant_jll),
        ),
    ),
    (
        "missing-from-dllist",
        (live_path, decoy) -> (
            [decoy],
            live_path,
            Ptr{Cvoid}(1),
            _ -> live_path,
            Base.pkgversion(Reactant.Reactant_jll),
        ),
    ),
    (
        "wrong-library-file",
        (live_path, decoy) -> (
            [decoy],
            live_path,
            Ptr{Cvoid}(1),
            _ -> decoy,
            Base.pkgversion(Reactant.Reactant_jll),
        ),
    ),
    (
        "missing-library-file",
        (live_path, decoy) -> (
            ["/nonexistent/kamerton/libReactantExtra.so"],
            live_path,
            Ptr{Cvoid}(1),
            _ -> "/nonexistent/kamerton/libReactantExtra.so",
            Base.pkgversion(Reactant.Reactant_jll),
        ),
    ),
)
    # Given: the live CPU Reactant library path and a separate same-named decoy file.
    live_path = Reactant.Reactant_jll.libReactantExtra
    mktempdir() do directory
        decoy = joinpath(directory, "libReactantExtra.so")
        write(decoy, "decoy-library")
        args = make_args(live_path, decoy)
        # When: the CPU runtime library check runs with this fault injected.
        failure = captured_failure(
            () -> REACTANT_EXTENSION._reactant_cpu_runtime_library_path(args...),
        )
        # Then: the check refuses with target_identity_not_observed.
        @test failure isa CapabilityRefused
        @test failure.message == "target_identity_not_observed"
    end
end

@testset "Should retain shared executor ownership when Reactant tests finish" begin
    # Given: the shared package and separately composed Reactant extension
    # When: the Reactant suite tests have executed
    # Then: shared runner contracts remain owned by Kamerton and the Reactant extension stays bound
    @test parentmodule(Kamerton._RunnerForwardExecutor) === Kamerton
    @test Base.get_extension(Kamerton, :KamertonReactantExt) === REACTANT_EXTENSION
end
