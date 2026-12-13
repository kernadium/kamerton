@testset "Should pair the passed deployment and preload without consulting ambient ENV when resolving ROCm" begin
    # Given: a synthetic ROCm tree accessed through an alias while ambient ROCM_PATH is invalid.
    environment = synthetic_reactant_rocm_environment()
    root = environment["ROCM_PATH"]
    alias = joinpath(mktempdir(), "sdk-alias")
    symlink(root, alias)
    environment["ROCM_PATH"] = alias
    # When: deployment and probe command resolve strictly from the passed environment.
    deployment = withenv("ROCM_PATH" => "invalid-ambient-setting") do
        KamertonReactantHost._reactant_rocm_deployment(environment)
    end
    command = KamertonReactantHost._reactant_probe_command(
        "",
        "rocm";
        inherited_environment = environment,
    )
    child = Dict(split(entry, '='; limit = 2) for entry in command.env)
    # Then: canonical paths and LD_PRELOAD pair with the passed deployment without mutating it.
    @test deployment.root == root
    @test deployment.hip_runtime == joinpath(root, "lib", "libamdhip64.so.7")
    @test split(deployment.preload, ':') == [
        joinpath(root, "lib", name) for name in (
            "libhsa-runtime64.so.1",
            "libamdhip64.so.7",
            "libhipblaslt.so.1",
            "librocblas.so.5",
        )
    ]
    @test child["ROCM_PATH"] == root && child["LD_PRELOAD"] == deployment.preload
    @test environment["ROCM_PATH"] == alias
end

@testset "Should refuse an invalid explicit SDK when ROCM_PATH is malformed [$fault]" for fault in
                                                                                          (
    "empty",
    "relative",
    "missing",
    "file",
    "colon",
    "space",
    "newline",
    "lowercase",
    "collision",
)
    # Given: an environment whose explicit ROCM_PATH or case-variant key is malformed.
    environment = synthetic_reactant_rocm_environment()
    root = environment["ROCM_PATH"]
    if fault == "lowercase"
        environment = Dict("rocm_path" => root)
    elseif fault == "collision"
        environment["rocm_path"] = root
    else
        environment["ROCM_PATH"] = Dict(
            "empty" => "",
            "relative" => "relative",
            "missing" => joinpath(root, "absent"),
            "file" => joinpath(root, "lib", "libamdhip64.so.7"),
            "colon" => root * ":other",
            "space" => root * " space",
            "newline" => root * "\n",
        )[fault]
    end
    # When: ROCm and CPU probe commands are constructed from that environment.
    cpu_command = KamertonReactantHost._reactant_probe_command(
        "",
        "cpu";
        inherited_environment = environment,
    )
    # Then: ROCm refuses the invalid SDK while CPU ignores it and imports no vendor module.
    @test_throws CapabilityRefused KamertonReactantHost._reactant_probe_command(
        "",
        "rocm";
        inherited_environment = environment,
    )
    @test "LD_PRELOAD=" in cpu_command.env
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should allow contained SONAME links and refuse bad targets when resolving [$fault]" for fault in
                                                                                                  (
    "contained",
    "missing",
    "escaped",
    "directory",
)
    # Given: a synthetic ROCm libamdhip64.so.7 symlink configured for the fault scenario.
    environment = synthetic_reactant_rocm_environment()
    root = environment["ROCM_PATH"]
    library = joinpath(root, "lib", "libamdhip64.so.7")
    destination =
        fault == "escaped" ? joinpath(mktempdir(), "foreign.so") : library * ".actual"
    mv(library, destination)
    if fault == "missing"
        destination *= ".absent"
    elseif fault == "directory"
        destination = mktempdir(root)
    end
    symlink(destination, library)
    # When: ROCm deployment resolves the SONAME entry.
    # Then: contained targets succeed and missing, escaped, or directory targets are refused.
    if fault == "contained"
        @test KamertonReactantHost._reactant_rocm_deployment(environment).hip_runtime ==
              library
    else
        @test_throws CapabilityRefused KamertonReactantHost._reactant_rocm_deployment(
            environment,
        )
    end
end

@testset "Should refuse an alias whose canonical preload root has separators when resolving ROCm" begin
    # Given: a symlink alias pointing to a directory whose canonical path contains spaces.
    directory = mktempdir()
    root = joinpath(directory, "SDK with spaces")
    mkdir(root)
    alias = joinpath(directory, "alias")
    symlink(root, alias)
    # When: deployment resolves the alias from ROCM_PATH.
    # Then: CapabilityRefused rejects the unrepresentable preload root.
    @test_throws CapabilityRefused KamertonReactantHost._reactant_rocm_deployment(
        Dict("ROCM_PATH" => alias),
    )
end

@testset "Should preserve loaded-path proof and wire representation when SONAME aliases are contained" begin
    # Given: the extension path authenticator loaded host-only alongside a contained SONAME alias.
    source = joinpath(@__DIR__, "../../ext/runtime/reactant_target_observation.jl")
    definitions = Meta.parseall(read(source, String)).args
    definition = only(
        filter(
            statement ->
                statement isa Expr &&
                statement.head === :function &&
                statement.args[1] isa Expr &&
                statement.args[1].args[1] === :_reactant_authenticated_hip_runtime_path,
            definitions,
        ),
    )
    fixture = Module(gensym(:LoadedHipPathControl))
    Core.eval(fixture, :(const Kamerton = $Kamerton))
    Core.eval(
        fixture,
        :(
            const _reactant_runtime_path_matches =
                $(KamertonReactantHost._reactant_runtime_path_matches)
        ),
    )
    Core.eval(fixture, definition)
    authenticate = getfield(fixture, :_reactant_authenticated_hip_runtime_path)
    environment = synthetic_reactant_rocm_environment()
    role = KamertonReactantHost._reactant_rocm_deployment(environment).hip_runtime
    actual = role * ".actual"
    mv(role, actual)
    symlink(actual, role)
    target = vcat(codeunits("gfx1151"), UInt8[0])
    # When: both role and resolved paths, foreign paths, and unterminated buffers are authenticated.
    # Then: contained paths preserve their wire string while foreign or malformed buffers refuse.
    for observed in (role, actual)
        path = vcat(codeunits(observed), UInt8[0])
        boundary, retained = Base.invokelatest(authenticate, target, path, role)
        @test boundary == length(target) && retained == observed
    end
    other = synthetic_reactant_rocm_environment()
    foreign = KamertonReactantHost._reactant_rocm_deployment(other).hip_runtime
    for observed in (foreign, actual * ".absent")
        @test_throws CapabilityRefused Base.invokelatest(
            authenticate,
            target,
            vcat(codeunits(observed), UInt8[0]),
            role,
        )
    end
    @test_throws CapabilityRefused Base.invokelatest(
        authenticate,
        target,
        collect(codeunits(role)),
        role,
    )
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should join runtime receipts to the selected library when verifying ROCm target join" begin
    # Given: a synthetic ROCm deployment with a contained SONAME alias and a target receipt.
    environment = synthetic_reactant_rocm_environment()
    role = KamertonReactantHost._reactant_rocm_deployment(environment).hip_runtime
    actual = role * ".actual"
    mv(role, actual)
    symlink(actual, role)
    target = (scheme = Kamerton._RUNNER_DEVICE_TARGET_SCHEME, value = "gfx1151")
    record = Dict{String,Any}(
        "pjrt_local_hardware_id" => "0",
        "hip_device_ordinal" => "0",
        "target_value" => "gfx1151",
        "runtime_version" => "70000",
        "runtime_path" => role,
        "runtime_sha256" => repeat("a", 64),
        "shim_path" => "build/reactant-hip-target/libkamerton_reactant_hip_target.so",
        "shim_sha256" => repeat("b", 64),
    )
    # When: target join validates matching paths against the selected and foreign environments.
    # Then: both role and alias match the selected SDK while another or invalid SDK refuses.
    for observed in (role, actual)
        record["runtime_path"] = observed
        parsed = Kamerton._parse_json(Kamerton._canonical_json(record))
        @test KamertonReactantHost._runner_require_reactant_target_join(
            parsed,
            target;
            environment,
        ) === nothing
        changed = synthetic_reactant_rocm_environment()
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            parsed,
            target;
            environment = changed,
        )
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            parsed,
            target;
            environment = Dict("ROCM_PATH" => "invalid-selected-root"),
        )
    end
end
