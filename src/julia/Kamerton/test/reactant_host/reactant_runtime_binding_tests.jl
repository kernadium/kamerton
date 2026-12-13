@testset "Should enter the latest world when the shipping callback loads its delayed runtime binding" begin
    # Given: the real shipping entry and a host-only delayed binding, not a GPU loader
    entry = normpath(joinpath(@__DIR__, "../../bin/reactant.jl"))
    fixture = Module(gensym(:ReactantEntryWorldFixture))
    paths = String[]
    Core.eval(fixture, :(const observed_paths = $paths))
    Core.eval(
        fixture,
        quote
            function include(path::AbstractString)
                push!(observed_paths, String(path))
                Core.eval(
                    @__MODULE__,
                    quote
                        const Reactant = (;
                            set_default_backend = backend -> throw(
                                Kamerton.RunnerError(:host_backend_observed, backend),
                            ),
                        )
                    end,
                )
            end
        end,
    )
    Base.include(fixture, entry)
    @test !isdefined(fixture, :Reactant)
    route = only(
        filter(
            row -> row["device_id"] == "gfx1151",
            Kamerton._runner_declared_execution_routes("julia"),
        ),
    )
    request = (;
        requested_execution = Kamerton._runner_execution(
            Kamerton._parse_json(Kamerton._canonical_json(route)),
        )
    )

    # When: the actual callback defines the runtime binding after entering its older world
    failure = captured_test_failure() do
        Base.invokelatest(
            getfield(fixture, :reactant_native_port),
            request,
            nothing,
            nothing,
            (),
        )
    end

    # Then: the new binding reaches the backend selection sentinel without loading a vendor
    @test failure isa RunnerError
    @test failure.code === :host_backend_observed
    @test failure.message == "rocm"
    @test paths == [joinpath(dirname(entry), "reactant_import.jl")]
    @test isdefined(fixture, :Reactant)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
@testset "Should resolve late extension artifact bindings when the original runtime projection resumes" begin
    # Given: an isolated extension owner and explicit mock projection callbacks, not loaded binaries
    extension = Module(gensym(:ReactantArtifactWorldFixture))
    expected = Dict{String,Any}("path" => "host-only-projection", "sha256" => "mock")
    Core.eval(extension, :(const expected_row = $expected))
    owners = Module[]
    rows = Dict{String,Any}[]
    resume =
        () -> begin
            Core.eval(
                extension,
                quote
                    _reactant_loaded_build_artifacts(loaded_artifact, failure) =
                        (expected_row,)
                end,
            )
            Kamerton._runner_collect_runtime_artifact_owners!(
                owners,
                rows,
                :reactant,
                extension,
            )
        end
    @test !isdefined(extension, :_reactant_loaded_build_artifacts)

    # When: the existing projection resumes from before the extension's binding and method existed
    resume()

    # Then: the late owner and mock row are retained without vendor loading
    @test owners == [extension]
    @test rows == [expected]
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should propagate typed failure when late extension artifact projection refuses" begin
    # Given: an isolated extension owner with a late-defined failure callback
    extension = Module(gensym(:ReactantArtifactFailureFixture))
    failure_resume =
        () -> begin
            Core.eval(
                extension,
                quote
                    _reactant_loaded_build_artifacts(loaded_artifact, failure) = throw(
                        failure(:snapshot_binding_failed, "host late projection refused"),
                    )
                end,
            )
            Kamerton._runner_collect_runtime_artifact_owners!(
                Module[],
                Dict{String,Any}[],
                :reactant,
                extension,
            )
        end
    # When: the original runtime projection reaches the newly defined callback
    # Then: its typed failure is propagated without reinterpretation
    @test_throws RunnerError "host late projection refused" failure_resume()
end

@testset "Should refuse absent extension when runtime artifacts require its owner" begin
    # Given: no extension owner is loaded
    # When: the existing projection requests Reactant runtime artifacts
    # Then: absence remains the existing typed failure
    @test_throws RunnerError "executing Reactant extension is not loaded" Kamerton._runner_collect_runtime_artifact_owners!(
        Module[],
        Dict{String,Any}[],
        :reactant,
        nothing,
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

module ReactantRuntimeProbeHostTestSupport
import Kamerton
include("../../ext/runtime/reactant_runtime_probe.jl")
end

@testset "Should extend only the guarded cold child deadline when a probe command is classified [$id]" for (
    id,
    arguments,
    expected,
) in (
    (
        "guarded-cold",
        ("--compiled-modules=no", "--depwarn=yes", "-L", "reactant_deprecation_guard.jl"),
        900.0,
    ),
    ("existing-cache", ("--compiled-modules=existing",), 90.0),
    (
        "cache-overrides-cold",
        (
            "--compiled-modules=no",
            "--compiled-modules=existing",
            "--depwarn=yes",
            "-L",
            "reactant_deprecation_guard.jl",
        ),
        90.0,
    ),
    ("unguarded-cold", ("--compiled-modules=no",), 90.0),
    ("foreign-guard", ("--compiled-modules=no", "--depwarn=yes", "-L", "foreign.jl"), 90.0),
    (
        "wrong-depwarn",
        ("--compiled-modules=no", "--depwarn=error", "-L", "reactant_deprecation_guard.jl"),
        90.0,
    ),
)
    # Given: the exact load options and a regular source-relative preload path.
    options = [
        endswith(argument, ".jl") ? normpath(joinpath(@__DIR__, "../..", argument)) :
        argument for argument in arguments
    ]
    command = `$(Base.julia_cmd()) $options -e nothing`
    # When: the existing process runner resolves its default, before any vendor import.
    timeout_seconds = ReactantRuntimeProbeHostTestSupport._probe_timeout_seconds(command)
    # Then: only the no-cache deprecation-guard child receives the longer finite bound.
    @test timeout_seconds == expected
end

@testset "Should retain explicit process limits when a host-only probe child exceeds them [$id]" for (
    id,
    script,
    timeout_seconds,
    byte_limit,
    reason,
) in (
    ("short-timeout", "sleep(10)", 0.05, 4096, "reactant_runtime_probe_timed_out"),
    (
        "output-limit",
        "print(repeat(\"x\", 256))",
        30.0,
        32,
        "reactant_runtime_probe_output_exceeded",
    ),
)
    # Given: a stdlib-only subprocess and the original explicit resource limits.
    command = `$(Base.julia_cmd()) --startup-file=no --history-file=no --depwarn=error --project=@stdlib -e $script`
    # When: the unchanged bounded runner waits, kills/reaps or rejects the retained output.
    # Then: the original typed refusal survives independently of the cold-load default.
    @test_throws CapabilityRefused reason ReactantRuntimeProbeHostTestSupport._run_probe(
        command;
        timeout_seconds,
        output_byte_limit = byte_limit,
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end
