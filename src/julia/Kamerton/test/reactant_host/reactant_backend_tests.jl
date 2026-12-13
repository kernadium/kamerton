using Libdl

@testset "Should refuse unsafe cached allocator settings when checked before client selection [$case_id]" for (
    case_id,
    configured,
    cached,
    fraction_text,
    cached_fraction,
    allowed,
) in (
    ("unset-default-true", nothing, true, "0.25", 0.25, false),
    ("unset-default-false", nothing, false, "0.25", 0.25, false),
    ("late-false", "false", true, "0.25", 0.25, false),
    ("late-true", "true", false, "0.25", 0.25, false),
    ("matching-disabled", "false", false, "0.25", 0.25, true),
    ("explicit-matching-enabled", "true", true, "0.25", 0.25, true),
    ("fraction-unset", "false", false, nothing, 0.25, false),
    ("fraction-out-of-range", "false", false, "1.5", 1.5, false),
    ("fraction-late-change", "false", false, "0.25", 0.75, false),
    ("fraction-matching-default", "false", false, "0.25", 0.25, true),
    ("fraction-matching-override", "true", true, "0.5", 0.5, true),
)
    # Given: the import-time cached settings and the caller's current declaration.
    environment = Dict{String,String}()
    configured === nothing || (environment["XLA_REACTANT_GPU_PREALLOCATE"] = configured)
    fraction_text === nothing ||
        (environment["XLA_REACTANT_GPU_MEM_FRACTION"] = fraction_text)
    # When: the backend-free safety policy checks them before any vendor/client access.
    failure = captured_test_failure(
        () -> KamertonReactantHost._require_reactant_gpu_allocator_configuration(
            environment,
            cached,
            cached_fraction,
        ),
    )
    # Then: unset/late changes refuse; explicit matching caller choices remain honored.
    @test allowed ? failure === nothing : failure isa CapabilityRefused
    @test get(environment, "XLA_REACTANT_GPU_PREALLOCATE", nothing) === configured
    @test get(environment, "XLA_REACTANT_GPU_MEM_FRACTION", nothing) === fraction_text
end

@testset "Should refuse loaded model construction when the Reactant implementation has not been imported" begin
    # Given: the declared CPU training route without importing Reactant.
    execution = runner_declared_execution("julia", "cpu"; backend = "reactant_xla")
    fixture = Kamerton._runner_prediction_support_fixture(execution)
    # When: the application requests the Reactant route without loading its runtime.
    failure = captured_test_failure(
        () -> load_prediction(fixture.configuration, fixture.parameters),
    )
    # Then: the missing runtime is named; a CPU BLAS predictor is not substituted.
    @test failure isa CapabilityRefused
    @test failure.message == "reactant_runtime_not_loaded"
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should preserve explicit allocator choices when a Reactant child is constructed [$choice]" for choice in
                                                                                                         (
    "true",
    "false",
)
    # Given: a caller's explicit allocator choice and a custom memory fraction override.
    inherited = Dict(
        "XLA_REACTANT_GPU_PREALLOCATE" => choice,
        "XLA_REACTANT_GPU_MEM_FRACTION" => "0.5",
    )
    # When: the normal command constructor supplies defaults without executing a runtime.
    command = KamertonReactantHost._reactant_probe_command(
        "nothing",
        "rocm";
        inherited_environment = inherited,
    )
    environment = Dict(split(entry, '='; limit = 2) for entry in command.env)
    # Then: explicit settings win over the launch defaults without mutating caller input.
    @test environment["XLA_REACTANT_GPU_PREALLOCATE"] == choice
    @test environment["XLA_REACTANT_GPU_MEM_FRACTION"] == "0.5"
    @test inherited == Dict(
        "XLA_REACTANT_GPU_PREALLOCATE" => choice,
        "XLA_REACTANT_GPU_MEM_FRACTION" => "0.5",
    )
end

@testset "Should export default GPU allocator settings and preserve overrides when the Reactant launcher runs" begin
    # Given: the public Julia launcher staged at its installed path with a stub runtime.
    pkg_root = normpath(joinpath(@__DIR__, "../.."))
    mktempdir() do dir
        staged_bin = joinpath(dir, "build", "bin")
        staged_cfg = joinpath(dir, "src", "julia", "Kamerton", "src", "configuration")
        stub_bin = joinpath(dir, "stub_bin")
        mkpath(staged_bin)
        mkpath(staged_cfg)
        mkpath(stub_bin)
        cp(
            joinpath(pkg_root, "src", "configuration", "kamerton-julia-threads.in"),
            joinpath(staged_cfg, "kamerton-julia-threads.in"),
        )
        launcher = joinpath(staged_bin, "kamerton-engine-julia")
        cp(joinpath(pkg_root, "bin", "kamerton-engine-julia.in"), launcher)
        chmod(launcher, 0o755)
        stub_julia = joinpath(stub_bin, "julia")
        write(
            stub_julia,
            "#!/bin/sh\nprintf 'PRE=%s|FRAC=%s\\n' \"\${XLA_REACTANT_GPU_PREALLOCATE:-}\" \"\${XLA_REACTANT_GPU_MEM_FRACTION:-}\"\n",
        )
        chmod(stub_julia, 0o755)
        base_env = Dict("PATH" => stub_bin, "JULIA_NUM_THREADS" => "1")
        # When: the launcher runs once with allocator variables unset and once with overrides.
        default_out = read(setenv(`$launcher`, base_env), String)
        override_env = merge(
            base_env,
            Dict(
                "XLA_REACTANT_GPU_PREALLOCATE" => "true",
                "XLA_REACTANT_GPU_MEM_FRACTION" => "0.5",
            ),
        )
        override_out = read(setenv(`$launcher`, override_env), String)
        # Then: unset launches receive false and 0.25 while caller overrides pass through.
        @test chomp(default_out) == "PRE=false|FRAC=0.25"
        @test chomp(override_out) == "PRE=true|FRAC=0.5"
    end
end

@testset "Should default only missing allocator keys when the environment helper mutates a mapping" begin
    # Given: empty and caller-overridden environment mappings.
    empty_env = Dict{String,String}()
    override_env = Dict(
        "XLA_REACTANT_GPU_PREALLOCATE" => "true",
        "XLA_REACTANT_GPU_MEM_FRACTION" => "0.6",
    )
    # When: applying default Reactant GPU allocator settings to both mappings.
    KamertonReactantHost._apply_default_reactant_gpu_allocator_environment!(empty_env)
    KamertonReactantHost._apply_default_reactant_gpu_allocator_environment!(override_env)
    # Then: unset keys take defaults while caller-supplied values remain unchanged.
    @test empty_env == Dict(
        "XLA_REACTANT_GPU_PREALLOCATE" => "false",
        "XLA_REACTANT_GPU_MEM_FRACTION" => "0.25",
    )
    @test override_env == Dict(
        "XLA_REACTANT_GPU_PREALLOCATE" => "true",
        "XLA_REACTANT_GPU_MEM_FRACTION" => "0.6",
    )
    # Planted-failure proofs for the launcher-template allocator default parser.
    @test KamertonReactantHost._reactant_launcher_allocator_default(
        "XLA_REACTANT_GPU_MEM_FRACTION",
    ) == "0.25"
    @test_throws ErrorException(
        "missing XLA_REACTANT_GPU_UNKNOWN default in " *
        normpath(joinpath(@__DIR__, "..", "..", "bin", "kamerton-engine-julia.in")),
    ) KamertonReactantHost._reactant_launcher_allocator_default("XLA_REACTANT_GPU_UNKNOWN")
    for mutated in (
        ": \"\${XLA_REACTANT_GPU_PREALLOCATE:=false}\"\n",
        ": \"\${XLA_REACTANT_GPU_MEM_FRACTION:-0.25}\"\n",
        ": \"\${XLA_REACTANT_GPU_MEM_FRACTION:=}\"\n",
    )
        @test_throws ErrorException(
            "missing XLA_REACTANT_GPU_MEM_FRACTION default in planted-launcher",
        ) KamertonReactantHost._parse_reactant_launcher_allocator_default(
            mutated,
            "XLA_REACTANT_GPU_MEM_FRACTION",
            "planted-launcher",
        )
    end
end

@testset "Should publish the parent failure before returning when child admission refuses [$id]" for (
    id,
    environment_conflict,
    expected_reason,
) in (
    ("unsupported-execution", false, "operation_not_implemented"),
    ("environment-conflict", true, "capabilities_execution_failed"),
)
    # Given: the actual shipping entry and an authenticated request, without vendor imports
    core = Kamerton
    fixture = Core.eval(@__MODULE__, :(module $(gensym(:ReactantParentRefusalFixture)) end))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/julia.jl"))
    evidence = RunnerOutputDeclaration(
        "capability_evidence",
        core._RUNNER_PROTOCOL_CONTRACT_ID,
        "application/json",
        "out/evidence.json",
    )
    document = RunnerTestSupport.request_document(
        verb = "capabilities",
        configuration = Dict(),
        expected_outputs = (evidence,),
    )
    if environment_conflict
        execution = runner_declared_execution("julia", "gfx1151")
        @test execution.device_id == "gfx1151"
        document["requested_execution"] = core._execution_object(execution)
    else
        document["requested_execution"]["backend_id"] = "unsupported_backend"
    end
    request = parse_request(core._canonical_json(document))
    mktempdir() do directory
        request_path = joinpath(directory, "request.json")
        report_path = joinpath(directory, "out", "report.json")
        write(request_path, core._runner_bytes(request.canonical_json))
        arguments = ("capabilities", "--request", request_path, "--report", report_path)
        # When: the public parent constructs its real child command and encounters admission failure
        observed = withenv(
            "LD_LIBRARY_PATH" => environment_conflict ? "parent-conflict" : nothing,
        ) do
            Base.invokelatest(getfield(fixture, :julia_ordinary_main), arguments)
        end
        # Then: the authentic failed report exists, no outputs/predicate evidence are fabricated
        @test observed == 1
        @test isfile(report_path)
        result = Dict(core._parse_json(read(report_path)).members)
        @test result["request_sha256"] == request.sha256
        @test result["status"] == "failed"
        @test result["exit_code"] == observed
        @test isempty(result["outputs"])
        @test result["refusal"] === nothing
        @test Dict(result["error"].members)["reason_code"] == expected_reason
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should share authenticated batch fixtures when alias controls inspect admission [$roster]" for roster in
                                                                                                         (
    "2a",
    "3",
)
    # Given: existing canonical helper definitions and no loaded vendor runtime
    fixture = reactant_host_lifecycle_fixture()
    previous = Base.active_project()
    # When: the existing fixture helpers construct two authenticated batches
    with_reactant_host_lifecycle_inputs(
        fixture,
        roster,
        "$roster-host-two-step",
    ) do prepared
        (; configuration, initial, batches, request, inputs) = prepared
        # Then: the separate controls consume the same request and batch identities
        @testset "Should admit distinct batch aliases when repeated canonical bytes enter ordinary train [$roster]" begin
            # Given: the constructed authenticated two-batch request
            # When: ordinary admission and input authentication check the aliases
            Kamerton._runner_admit_ordinary(
                KamertonReactantHost._RunnerReactantExecutor(nothing),
                request,
            )
            authenticated = Kamerton._authenticate_dispatch_inputs(request, inputs)
            # Then: paths are unique while each alias retains exact authenticated source content
            @test Kamerton._runner_train_roles(request.inputs) == ("00000000", "00000001")
            @test length(unique(reference.path for reference in request.inputs)) ==
                  length(request.inputs)
            @test authenticated == inputs
            for ordinal in ("00000000", "00000001"), role in ("input", "target")
                alias = batches["step_$(ordinal)_$role"]
                original = initial[role]
                @test alias.bytes == original.bytes
                @test (alias.reference.byte_count, alias.reference.sha256) ==
                      (original.reference.byte_count, original.reference.sha256)
                @test alias.reference.path != original.reference.path
            end
        end
        @testset "Should refuse a reused input path when a second authenticated batch aliases it [$roster]" begin
            # Given: a second batch deliberately reusing the first input path
            duplicate = copy(batches)
            source = batches["step_00000000_input"]
            duplicate["step_00000001_input"] = RunnerArtifactPayload(
                RunnerArtifactReference(
                    "step_00000001_input",
                    source.reference.contract_id,
                    source.reference.media_type,
                    source.reference.path,
                    source.reference.byte_count,
                    source.reference.sha256,
                ),
                Kamerton._runner_bytes(source.bytes),
            )
            # When: ordinary request construction checks the duplicate paths
            # Then: the existing uniqueness guard refuses without changing the original batches
            @test_throws RunnerError r"input paths must be unique" Base.invokelatest(
                getfield(fixture, :reactant_canonical_lifecycle_request),
                configuration,
                "train",
                "$roster-duplicate-control",
                duplicate,
            )
        end
    end
    @test Base.active_project() == previous
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should classify declared route predicates honestly when Reactant registration composes [$kind]" for (
    kind,
    classification,
) in (
    ("native_matrix_core_on_this_device", "compile_target"),
    ("vector_instruction_route_present", "compile_target"),
    ("software_managed_shared_memory_route_present", "compile_target"),
    ("library_accelerated", "compile_target"),
    ("type_present", "runtime_query"),
    ("target_identity_observed", "runtime_query"),
    ("execution_environment_strict_scalar_semantics", "runtime_query"),
)
    # Given: the existing ordinary Reactant registration helper, not activated protected bytes
    registrations = Kamerton._runner_reactant_capability_registrations("host-control")
    # When: its rows for one existing predicate kind are inspected
    rows = filter(row -> row.predicate_kind == kind, registrations)
    # Then: declarations carry compile_target and explicit no-claim reasons; queries remain queries
    @test !isempty(rows)
    @test all(row -> row.evaluation_classification == classification, rows)
    if kind in (
        "native_matrix_core_on_this_device",
        "vector_instruction_route_present",
        "software_managed_shared_memory_route_present",
    )
        @test all(
            row -> endswith(row.unsupported_reason_code, "not_claimed_use_not_observed"),
            rows,
        )
    elseif kind == "library_accelerated"
        @test all(
            row ->
                row.unsupported_reason_code ==
                "library_acceleration_not_claimed_by_shape_limited_8x8_probe",
            rows,
        )
    end
end

@testset "Should retain native crash handling when the shipping operation throws unexpectedly [$id]" for (
    id,
    failure,
) in (
    ("error-exception", ErrorException("host unexpected operation")),
    ("method-error", MethodError(identity, (1, 2))),
)
    # Given: the actual shipping entry and its entry-error boundary
    fixture = Core.eval(@__MODULE__, :(module $(gensym(:JuliaCrashFixture)) end))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/julia.jl"))
    # When: the shipping catch boundary receives an unexpected programming error
    observed = captured_test_failure() do
        try
            throw(failure)
        catch caught
            Kamerton._runner_entry_error(caught, "julia")
        end
    end
    entry_crash = captured_test_failure() do
        Base.invokelatest(getfield(fixture, :julia_ordinary_main), nothing)
    end
    # Then: the original cause escapes, rather than becoming exit4 or a protocol refusal
    @test observed === failure
    @test entry_crash isa MethodError
end

@testset "Should retain existing exit classification when the shipping operation has a typed failure [$id]" for (
    id,
    code,
    expected,
) in (
    ("request", :invalid_request, 2),
    ("publication", :output_commit_failed, 4),
)
    # Given: the actual shipping entry and an existing typed protocol failure
    fixture = Core.eval(@__MODULE__, :(module $(gensym(:JuliaTypedEntryFixture)) end))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/julia.jl"))
    # When: the shipping boundary classifies that existing typed failure
    result =
        Kamerton._runner_entry_error(RunnerError(code, "host typed entry failure"), "julia")
    # Then: invalid request and publication retain their existing exit classes
    @test result == expected
    if code === :invalid_request
        @test Base.invokelatest(getfield(fixture, :julia_ordinary_main), ()) == expected
    end
end

@testset "Should return typed refusal when the Reactant extension is unavailable" begin
    # Given: the backend-free Julia family package without its optional Reactant extension
    @test Base.get_extension(Kamerton, :KamertonReactantExt) === nothing

    # When: Reactant runtime resolution reaches the optional-backend boundary
    refusal = captured_test_failure() do
        observe_reactant_runtime("cpu")
    end

    # Then: absence is a stable typed capability refusal rather than a false CPU route
    @test refusal isa CapabilityRefused
    @test refusal.message == "reactant_runtime_unavailable"
end

@testset "Should reject an absent or unrelated runtime handle without any HIP query when normpath supplies the fixture" begin
    # Given: fixture inputs from normpath
    library = normpath(
        joinpath(
            @__DIR__,
            "../../../../../build/reactant-hip-target/libkamerton_reactant_hip_target.so",
        ),
    )
    isfile(library) || error("Required Reactant target bridge was not built: $library")
    # This bridge itself has no HIP dependency. Its own handle cannot establish
    # a PJRT/HIP join; no Reactant or GPU runtime is imported for these controls.
    Libdl.dlopen(library) do handle
        query = Libdl.dlsym(handle, :kamerton_reactant_hip_target)
        for (runtime_handle, expected) in ((C_NULL, -1), (handle, -5))
            ordinal, version = Ref{Cint}(-1), Ref{Cint}(0)
            target, path = zeros(UInt8, 256), zeros(UInt8, 4096)
            status = ccall(
                query,
                Cint,
                (
                    Ptr{Cvoid},
                    Cint,
                    Ref{Cint},
                    Ref{Cint},
                    Ptr{UInt8},
                    Csize_t,
                    Ptr{UInt8},
                    Csize_t,
                ),
                runtime_handle,
                Cint(7),
                ordinal,
                version,
                target,
                length(target),
                path,
                length(path),
            )
            # When: ccall consumes the prepared inputs
            # Then: reject an absent or unrelated runtime handle without any HIP query
            @test status == expected
            @test ordinal[] == -1 && version[] == 0
            @test all(iszero, target) && all(iszero, path)
        end
    end
end

@testset "Should join the executed local hardware ordinal without a second visibility remap when Cint supplies the fixture" begin
    # Given: fixture inputs from Cint
    calls = Cint[]
    observed = (;
        status = 0,
        queried_ordinal = Cint(7),
        target_value = "gfx1151:xnack-",
        runtime_version = Cint(71526333),
        runtime_path = "/declared/hip/runtime.so",
    )
    query = ordinal -> (push!(calls, ordinal); observed)
    joined =
        KamertonReactantHost._reactant_hip_target_join(Int64(7), "gfx1151:xnack-", query)
    # When: KamertonReactantHost._reactant_hip_target_join consumes the prepared inputs
    # Then: join the executed local hardware ordinal without a second visibility remap
    @test calls == Cint[7]
    @test joined.pjrt_local_hardware_id == joined.hip_device_ordinal == 7
    @test joined.scheme == "hip_gcn_arch_name" && joined.value == "gfx1151:xnack-"
    @test joined.runtime_path == observed.runtime_path &&
          joined.runtime_version == observed.runtime_version
    for local_id in (-1, true, UInt64(typemax(Cint)) + 1, nothing)
        failure = captured_test_failure() do
            KamertonReactantHost._reactant_hip_target_join(local_id, "gfx1151:xnack-", query)
        end
        @test failure isa CapabilityRefused &&
              failure.message == "target_identity_not_observed"
        @test calls == Cint[7]
    end
    for changed in (
        (; observed..., status = 1),
        (; observed..., queried_ordinal = Cint(0)),
        (; observed..., target_value = ""),
        (; observed..., target_value = "gfx1151"),
    )
        failure = captured_test_failure() do
            KamertonReactantHost._reactant_hip_target_join(7, "gfx1151:xnack-", _ -> changed)
        end
        @test failure isa CapabilityRefused &&
              failure.message == "target_identity_not_observed"
    end
    # Unrelated execution exceptions remain execution errors, not invented observations.
    @test_throws ErrorException KamertonReactantHost._reactant_hip_target_join(
        7,
        "gfx1151:xnack-",
        _ -> error("unrelated execution failure"),
    )
end

@testset "Should reject an unknown Reactant backend when runtime resolution is requested" begin
    # Given: one backend identity outside the closed CPU and ROCm registry
    unknown_backend_id = "unknown_backend_a"

    # When: the public runtime boundary validates the request
    failure = captured_test_failure() do
        observe_reactant_runtime(unknown_backend_id)
    end

    # Then: configuration fails before optional-package or runtime probing
    @test failure isa ConfigurationError
    @test failure.message == "Reactant backend_id is outside the closed registry"
end
include("reactant_runtime_binding_tests.jl")
