@testset "Should forward a crash failure when the native child terminates by signal [$signal]" for signal in
                                                                                                   (
    "TERM",
    "KILL",
)
    # Given: the shipping child-forwarding seam and a host-only child with a stderr marker
    diagnostics = IOBuffer()
    script = "printf 'native-child-signal-marker\\n' >&2; kill -" * signal * raw" $$"
    command = Cmd(["/bin/sh", "-c", script])
    # When: the child really dies by signal and its actual process result is forwarded
    child = run(pipeline(ignorestatus(command); stderr = diagnostics))
    result = KamertonReactantHost._reactant_child_exitcode(child)
    # Then: signal death cannot become protocol success or a typed protocol exit
    @test child.exitcode == 0 && child.termsignal > 0 && !success(child)
    @test result == 128 + child.termsignal
    @test result ∉ (0, 2, 3, 4, 5)
    @test String(take!(diagnostics)) == "native-child-signal-marker\n"
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain the ordinary exit when the native child exits normally [$code]" for code in
                                                                                            (
    0,
    1,
    2,
    3,
    4,
    5,
    17,
)
    # Given: the shipping child-forwarding seam and a host-only child with an ordinary exit
    diagnostics = IOBuffer()
    command = Cmd(["/bin/sh", "-c", "printf 'native-child-exit-marker\\n' >&2; exit $code"])
    # When: ordinary process termination crosses the same shipping forwarding seam
    child = run(pipeline(ignorestatus(command); stderr = diagnostics))
    result = KamertonReactantHost._reactant_child_exitcode(child)
    # Then: existing success, typed failures and native crash exits retain code and stderr
    @test child.termsignal == 0
    @test result == code
    @test String(take!(diagnostics)) == "native-child-exit-marker\n"
end

@testset "Should scope runtime settings to the probe when a declared backend is requested [$backend]" for backend in
                                                                                                          (
    "cpu",
    "rocm",
)
    # Given: a caller environment and a script that must remain a single command argument
    inherited = Dict(
        "PATH" => "/usr/bin",
        "JULIA_LOAD_PATH" => "caller-only",
        "UNRELATED_SETTING" => "preserved",
    )
    backend == "rocm" && merge!(inherited, synthetic_reactant_rocm_environment())
    original = copy(inherited)
    script = "println(\"one argument\")"

    # When: constructing the existing child's command without loading Reactant or spawning
    command = KamertonReactantHost._reactant_probe_command(
        script,
        backend;
        julia_command = Cmd(["julia"]),
        inherited_environment = inherited,
    )
    environment = Dict(split(entry, '='; limit = 2) for entry in command.env)
    project = normpath(joinpath(@__DIR__, "../../environments/reactant"))

    # Then: the committed environment and exact route policy apply only to the child
    @test collect(command) == [
        "julia",
        "--startup-file=no",
        "--history-file=no",
        "--compiled-modules=existing",
        "--project=$project",
        "-e",
        "import Logging, StyledStrings; " * script,
        backend,
    ]
    @test environment["LD_PRELOAD"] == (
        backend == "cpu" ? "" :
        KamertonReactantHost._reactant_rocm_deployment(inherited).preload
    )
    @test environment["XLA_FLAGS"] == ""
    @test environment["JULIA_LOAD_PATH"] == "@:@stdlib"
    @test environment["XLA_REACTANT_GPU_PREALLOCATE"] == "false"
    @test environment["XLA_REACTANT_GPU_MEM_FRACTION"] == "0.25"
    @test environment["UNRELATED_SETTING"] == "preserved"
    @test inherited == original
    if backend == "cpu"
        @test all(
            name -> environment[name] == "",
            ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"),
        )
    end
    @test isfile(joinpath(project, "Project.toml"))
    @test isfile(joinpath(project, "Manifest.toml"))
end

@testset "Should resolve the delayed native import relative to source when the caller changes working directory" begin
    # Given: the shipping entry and an isolated host include observer, not a GPU loader
    entry = normpath(joinpath(@__DIR__, "../../bin/reactant.jl"))
    expected = joinpath(dirname(entry), "reactant_import.jl")
    fixture = Module(gensym(:ReactantEntryPathFixture))
    paths = String[]
    Core.eval(fixture, :(const observed_paths = $paths))
    Core.eval(
        fixture,
        quote
            function include(path::AbstractString)
                push!(observed_paths, String(path))
                throw(Kamerton.RunnerError(:host_import_observed, String(path)))
            end
        end,
    )
    Base.include(fixture, entry)
    caller_directory = pwd()

    # When: the actual shipping function reaches its delayed include from another directory
    mktempdir() do directory
        withenv(
            "XLA_REACTANT_GPU_PREALLOCATE" => nothing,
            "XLA_REACTANT_GPU_MEM_FRACTION" => nothing,
        ) do
            cd(directory) do
                failure = captured_test_failure() do
                    Base.invokelatest(
                        getfield(fixture, :reactant_native_port),
                        nothing,
                        nothing,
                        nothing,
                        (),
                    )
                end
                # Then: allocator defaults apply before the source-owned import reaches Reactant
                @test failure isa RunnerError
                @test failure.code === :host_import_observed
                @test failure.message == expected
                @test ENV["XLA_REACTANT_GPU_PREALLOCATE"] == "false"
                @test ENV["XLA_REACTANT_GPU_MEM_FRACTION"] == "0.25"
                @test paths == [expected]
                @test isabspath(only(paths)) && isfile(only(paths))
                @test !isfile(joinpath(directory, "reactant_import.jl"))
            end
        end
    end
    @test pwd() == caller_directory
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should refuse inherited conflicts when a probe is constructed [$case_id]" for (
    case_id,
    backend,
    name,
    value,
) in (
    ("rocm-preload", "rocm", "LD_PRELOAD", "/other.so"),
    ("rocm-autotuner-disabled", "rocm", "XLA_FLAGS", "--xla_gpu_autotune_level=0"),
    (
        "rocm-level3-is-not-an-environment-override",
        "rocm",
        "XLA_FLAGS",
        "--xla_gpu_autotune_level=3",
    ),
    ("rocm-extra-flags", "rocm", "XLA_FLAGS", "--xla_gpu_autotune_level=0 --other"),
    ("rocm-override", "rocm", "HSA_OVERRIDE_GFX_VERSION", "11.0.0"),
    ("rocm-library-path", "rocm", "LD_LIBRARY_PATH", "/other/lib"),
    ("rocm-sdk-library-path", "rocm", "LD_LIBRARY_PATH", :rocm_sdk_lib),
    ("cpu-preload", "cpu", "LD_PRELOAD", "/other.so"),
    ("cpu-ftz-flag", "cpu", "XLA_FLAGS", "--xla_cpu_ftz=false"),
    ("cpu-override", "cpu", "HSA_OVERRIDE_GFX_VERSION", "11.0.0"),
    ("cpu-library-path", "cpu", "LD_LIBRARY_PATH", "/other"),
    ("cpu-hip-visible", "cpu", "HIP_VISIBLE_DEVICES", "0"),
    ("cpu-rocr-visible", "cpu", "ROCR_VISIBLE_DEVICES", "0"),
    ("cpu-cuda-visible", "cpu", "CUDA_VISIBLE_DEVICES", "0"),
)
    # Given: a conflicting inherited setting rather than the declared runtime policy
    inherited =
        backend == "rocm" ? synthetic_reactant_rocm_environment() : Dict{String,String}()
    inherited[name] =
        value === :rocm_sdk_lib ? joinpath(inherited["ROCM_PATH"], "lib") : value
    original = copy(inherited)

    # When: command construction validates the environment before any child exists
    failure = captured_test_failure() do
        KamertonReactantHost._reactant_probe_command(
            "",
            backend;
            inherited_environment = inherited,
        )
    end

    # Then: a typed refusal names the conflict and never rewrites the caller's environment
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_environment_conflict: " * name
    @test inherited == original
end

@testset "Should preserve compatible selections when ROCm probe settings are already declared" begin
    # Given: exact declared settings and an explicit physical device selection
    inherited = synthetic_reactant_rocm_environment()
    merge!(
        inherited,
        Dict(
            "LD_PRELOAD" =>
                KamertonReactantHost._reactant_rocm_deployment(inherited).preload,
            "XLA_FLAGS" => "",
            "HIP_VISIBLE_DEVICES" => "0",
            "ROCR_VISIBLE_DEVICES" => "0",
        ),
    )

    # When: constructing a ROCm child without executing it
    command = KamertonReactantHost._reactant_probe_command(
        "",
        "rocm";
        inherited_environment = inherited,
    )
    environment = Dict(split(entry, '='; limit = 2) for entry in command.env)

    # Then: compatible inherited policy is retained and no architecture override is added
    @test all(pair -> environment[pair.first] == pair.second, inherited)
    @test !haskey(environment, "HSA_OVERRIDE_GFX_VERSION")
end

@testset "Should authenticate the launcher manifest and reject a foreign copy when a shipping backend starts" begin
    # Given: the actual pinned project used by the shipping launcher.
    relative = Kamerton._RUNNER_EXECUTION_MANIFEST
    manifest = joinpath(Kamerton._runner_repository_root(), relative)
    project = joinpath(dirname(manifest), "Project.toml")
    previous = Base.ACTIVE_PROJECT[]
    try
        Base.ACTIVE_PROJECT[] = project
        # When: each runner binds its actual dependency lock.
        expected = Dict{String,Any}(
            "files" => Any[Dict{String,Any}(
                "path" => relative,
                "sha256" => bytes2hex(open(Kamerton.sha256, manifest)),
            )],
            "absence_reason" => nothing,
        )
        for route in (:host, :reactant)
            @test Kamerton._runner_dependency_locks(route) == expected
        end
        # Then: a core-only test project, a missing manifest and even a bit-identical
        # manifest at another location cannot be presented as the launcher's environment.
        Base.ACTIVE_PROJECT[] = joinpath(
            Kamerton._runner_repository_root(),
            "src",
            "julia",
            "Kamerton",
            "Project.toml",
        )
        for route in (:host, :reactant)
            @test_throws RunnerError Kamerton._runner_dependency_locks(route)
        end
        mktempdir() do directory
            Base.ACTIVE_PROJECT[] = joinpath(directory, "Project.toml")
            for route in (:host, :reactant)
                @test_throws RunnerError Kamerton._runner_dependency_locks(route)
            end
            cp(project, Base.ACTIVE_PROJECT[])
            cp(manifest, joinpath(directory, "Manifest.toml"))
            for route in (:host, :reactant)
                @test_throws RunnerError Kamerton._runner_dependency_locks(route)
            end
        end
        @test_throws RunnerError Kamerton._runner_dependency_locks(:unknown)
    finally
        Base.ACTIVE_PROJECT[] = previous
    end
    @test Base.ACTIVE_PROJECT[] == previous
end

@testset "Should reject missing or stale loaded artifact inventory without inventing runtime proof when Kamerton._runner_repository_root supplies the fixture" begin
    # An explicit mock loader inventory exercises the existing file-identity projection only.
    # It does not load a shim, Reactant, or a device runtime.
    # Given: fixture inputs from Kamerton._runner_repository_root
    root = Kamerton._runner_repository_root()
    mktempdir(root; prefix = "runtime-evidence-test-") do directory
        artifact = joinpath(directory, "fixture.so")
        relative = relpath(artifact, root)
        write(artifact, "first fixture bytes")
        # When: relpath consumes the prepared inputs
        # Then: reject missing or stale loaded artifact inventory without inventing runtime proof
        @test_throws RunnerError Kamerton._runner_loaded_artifact(relative, String[])
        @test_throws RunnerError Kamerton._runner_loaded_artifact(
            relative,
            [joinpath(directory, "stale.so")],
        )
        first = Kamerton._runner_loaded_artifact(relative, [artifact])
        @test first == Dict{String,Any}(
            "path" => relative,
            "sha256" => bytes2hex(Kamerton.sha256("first fixture bytes")),
        )
        write(artifact, "changed fixture bytes")
        changed = Kamerton._runner_loaded_artifact(relative, [artifact])
        @test changed["sha256"] == bytes2hex(Kamerton.sha256("changed fixture bytes"))
        @test changed != first # The report never reuses a stale cached file digest.
        @test_throws RunnerError Kamerton._runner_loaded_artifact(
            relative * ".missing",
            [artifact],
        )
    end
    @test Base.get_extension(Kamerton, :KamertonReactantExt) === nothing
    @test_throws RunnerError Kamerton._runner_build_artifacts(:reactant)
    @test_throws RunnerError Kamerton._runner_build_artifacts(:unknown)
end
@testset "Should pin every compiled consumer of the corrected tiny dot when given every other existing site is explicitly classified as not reaching" begin
    # The options object alone is insufficient: deleting a consumer's pin must
    # fail this closed regression even when the compiler default happens to be 100.
    extension = joinpath(@__DIR__, "../../ext")
    entries = String[]
    classified = Dict{Tuple{String,String},Int}()
    compute_source = replace(
        read(joinpath(extension, "compute/reactant_compute_backend.jl"), String),
        r"\s+" => " ",
    )
    @test occursin("_reactant_dot_compile_options()", compute_source)
    @test occursin("Reactant.Compiler.enzyme_pass", compute_source)
    @test occursin("xla_allow_excess_precision = false", compute_source)
    @test occursin("Reactant.Ops.optimization_barrier", compute_source)
    for (entry, count) in (("step_fn", 1),)
        @test occursin(
            "Reactant.@compile compile_options = _reactant_compute_compile_options(; donate, sync) client = client " *
            entry,
            compute_source,
        )
        push!(entries, entry)
        classified[("reactant_compute_backend.jl", entry)] = count
    end
    # Given: every other existing site is explicitly classified as not reaching
    # the widened helper.
    for (file, entry, count) in (
        ("reactant_runner_capabilities.jl", "_traced_capability_matmul_probe", 1),
        ("reactant_runner_capabilities.jl", "_traced_reactant_capability_battery", 1),
        ("reactant_runner_capabilities.jl", "_traced_reactant_dtype_probe", 1),
    )
        classified[(file, entry)] = count
    end
    # When: all sites, including unknown traced entry names, are enumerated.
    calls = String[]
    autotuned_calls = String[]
    observed = Dict{Tuple{String,String},Int}()
    for (directory, _, files) in walkdir(extension), name in files
        file = joinpath(directory, name)
        endswith(file, ".jl") || continue
        # Formatting may wrap a macro header; retain every site and its closed
        # option grammar rather than accidentally interpreting one physical line.
        source = replace(read(file, String), r"\s+" => " ")
        for fragment in Iterators.drop(split(source, "Reactant.@compile"), 1)
            header = match(
                r"^\s+(?:compile_options\s*=\s*(?:_reactant_dot_compile_options\(\)|_reactant_compute_compile_options\(\s*;\s*donate\s*,\s*sync\s*\)|_reactant_autotune_compile_options\(\s*;\s*synchronous\s*=\s*(?:true|false)\s*,?\s*\))\s+(?:client\s*=\s*client\s+)?)([A-Za-z_]\w*)\(",
                fragment,
            )
            @test header !== nothing
            header === nothing && continue
            key = (basename(file), String(header.captures[1]))
            observed[key] = get(observed, key, 0) + 1
            line = "Reactant.@compile" * header.match
            push!(autotuned_calls, line)
            any(entry -> occursin(entry * "(", line), entries) || continue
            push!(calls, line)
        end
    end
    # Then: a new site cannot pass until its numerical ownership is classified.
    @test sum(values(observed)) == 4
    @test observed == classified
    @test all(
        line ->
            occursin("_reactant_autotune_compile_options(", line) ||
            occursin("_reactant_dot_compile_options()", line) ||
            occursin("_reactant_compute_compile_options(; donate, sync)", line),
        autotuned_calls,
    )
    @test length(calls) == 1
    @test all(
        line ->
            occursin("compile_options = _reactant_dot_compile_options()", line) ||
            occursin(
                "compile_options = _reactant_compute_compile_options(; donate, sync)",
                line,
            ),
        calls,
    )
end
