@testset "Should authenticate the closed CPU target record when host metadata is projected" begin
    # Given: a host-only metadata control with a synthetic regular runtime library file
    core = Kamerton
    mktempdir() do directory
        runtime_path = joinpath(directory, "libReactantExtra.so")
        write(runtime_path, "synthetic-cpu-reactant-library")
        runtime_sha256 = repeat("c", 64)
        metadata =
            KamertonReactantHost._runner_reactant_cpu_target_join(3, "cpu", runtime_path)
        target = (scheme = metadata.scheme, value = metadata.value)
        # When: the actual production serializer and validator consume the closed record
        record = KamertonReactantHost._runner_reactant_cpu_target_record(
            metadata,
            runtime_sha256,
        )
        parsed = core._parse_json(core._canonical_json(record))
        # Then: host tuple, local ordinal, runtime path and digest survive without HIP facts
        @test record == Dict(
            "pjrt_local_hardware_id" => "3",
            "target_value" => metadata.value,
            "runtime_path" => runtime_path,
            "runtime_sha256" => runtime_sha256,
        )
        @test KamertonReactantHost._runner_require_reactant_target_join(parsed, target) ===
              nothing
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should reject substituted CPU evidence when a target record is authenticated [$id]" for (
    id,
    field,
    value,
) in (
    ("negative-ordinal", "pjrt_local_hardware_id", "-1"),
    ("oversize-ordinal", "pjrt_local_hardware_id", string(Int(typemax(Cint)) + 1)),
    ("boolean-ordinal", "pjrt_local_hardware_id", true),
    ("another-host", "target_value", "another-host"),
    ("invented-hip", "hip_device_ordinal", "0"),
    ("missing-runtime-path", "runtime_path", "/nonexistent/kamerton/libReactantExtra.so"),
    ("relative-runtime-path", "runtime_path", "lib/libReactantExtra.so"),
    ("traversal-runtime-path", "runtime_path", "/nonexistent/../etc/passwd"),
    ("nul-runtime-path", "runtime_path", "/nonexistent/lib\0ReactantExtra.so"),
    ("invalid-runtime-sha256", "runtime_sha256", "not-a-sha256"),
)
    # Given: the CPU closed record with exactly one substituted field
    core = Kamerton
    mktempdir() do directory
        runtime_path = joinpath(directory, "libReactantExtra.so")
        write(runtime_path, "synthetic-cpu-reactant-library")
        metadata =
            KamertonReactantHost._runner_reactant_cpu_target_join(0, "cpu", runtime_path)
        record = KamertonReactantHost._runner_reactant_cpu_target_record(
            metadata,
            repeat("c", 64),
        )
        record[field] = value
        target = (scheme = metadata.scheme, value = metadata.value)
        # When: ordinary record admission checks the substitution
        # Then: no alternate ordinal, host identity, runtime path/digest or HIP field authenticates
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            core._parse_json(core._canonical_json(record)),
            target,
        )
    end
end

@testset "Should retain HIP validation when target record variants cannot be interchanged" begin
    # Given: ordinary host metadata and an explicitly synthetic HIP validation fixture
    core = Kamerton
    mktempdir() do directory
        cpu_runtime_path = joinpath(directory, "libReactantExtra.so")
        write(cpu_runtime_path, "synthetic-cpu-reactant-library")
        metadata = KamertonReactantHost._runner_reactant_cpu_target_join(
            0,
            "cpu",
            cpu_runtime_path,
        )
        cpu = core._parse_json(
            core._canonical_json(
                KamertonReactantHost._runner_reactant_cpu_target_record(
                    metadata,
                    repeat("c", 64),
                ),
            ),
        )
        host_target = (scheme = metadata.scheme, value = metadata.value)
        hip_target = (scheme = core._RUNNER_DEVICE_TARGET_SCHEME, value = "gfx1151")
        environment = synthetic_reactant_rocm_environment()
        record = Dict{String,Any}(
            "pjrt_local_hardware_id" => "0",
            "hip_device_ordinal" => "0",
            "target_value" => "gfx1151",
            "runtime_version" => "70000",
            "runtime_path" =>
                KamertonReactantHost._reactant_rocm_deployment(environment).hip_runtime,
            "runtime_sha256" => repeat("a", 64),
            "shim_path" => "build/reactant-hip-target/libkamerton_reactant_hip_target.so",
            "shim_sha256" => repeat("b", 64),
        )
        hip = core._parse_json(core._canonical_json(record))
        # When: the unchanged HIP validator and each opposite-scheme join consume those records
        # Then: HIP validates as before; cross-use and another HIP ordinal both refuse
        @test KamertonReactantHost._runner_require_reactant_target_join(
            hip,
            hip_target;
            environment,
        ) === nothing
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            cpu,
            hip_target,
        )
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            hip,
            host_target,
        )
        record["hip_device_ordinal"] = "1"
        @test_throws RunnerError KamertonReactantHost._runner_require_reactant_target_join(
            core._parse_json(core._canonical_json(record)),
            hip_target,
        )
    end
end

@testset "Should retain a refusal-only CPU authority when no allocation target was observed" begin
    # Given: the actual CPU source declaration without a runtime observation or producer
    core = Kamerton
    request = reactant_cpu_test_request()
    observation = (observed = false, explanation = "host-only missing allocation control")
    # When: existing authority and refusal composition run without inventing an observed target
    authority = KamertonReactantHost._runner_reactant_observation_authority(
        request,
        observation,
        ("host-control",),
    )
    refusal = KamertonReactantHost._runner_reactant_observation_refusal(
        request,
        observation,
        authority,
    )
    # Then: implementation availability never substitutes for an observed allocation target.
    @test authority.target_scheme == core._RUNNER_HOST_TARGET_SCHEME
    @test authority.target_identity === nothing &&
          authority.producer_identity_sha256 === nothing
    @test refusal.result.exit_code == 5
    @test KamertonReactantHost._runner_reactant_route(request.requested_execution)
    @test_throws core._RunnerObservedCapabilityRefusal KamertonReactantHost._runner_require_reactant_observation(
        request,
        observation,
        authority,
    )
end

@testset "Should bind CPU runtime references when the existing assessment identity is used" begin
    # Given: a synthetic host-only capability authority, not registration or physical proof
    core = Kamerton
    execution = reactant_cpu_test_execution()
    authority = RunnerCapabilityAuthority(
        execution;
        target_identity_scheme = core._RUNNER_HOST_TARGET_SCHEME,
        target_identity_value = core._runner_host_target_value(),
        producer_identity_sha256 = repeat("a", 64),
        producer_argv = ("host-control",),
    )
    evidence = (root = Dict("assessment_identity" => "host-assessment"),)
    reference = (provenance_class = "runtime_query", query_id = "host-assessment")
    # When: the existing query projection/authentication binds a CPU runtime fact
    query = core._runner_capability_query_id(evidence, authority, "type_present")
    admitted = core._runner_require_assessment_query(reference, evidence, authority)
    # Then: references bind that exact assessment and a substituted identity refuses
    @test query == "host-assessment"
    @test admitted === nothing
    @test_throws RunnerError "assessment identity" core._runner_require_assessment_query(
        (provenance_class = "runtime_query", query_id = "different"),
        evidence,
        authority,
    )
end

@testset "Should refuse a conflicting child environment when the admitted ordinary CPU request is parsed" begin
    # Given: a real source-declared CPU request and the shipping launcher entry
    core = Kamerton
    request = reactant_cpu_test_request()
    fixture = Core.eval(@__MODULE__, :(module $(gensym(:JuliaCpuCommandFixture)) end))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/julia.jl"))
    # When: the admitted route reaches the child policy with a conflicting loader path
    mktempdir(core._runner_repository_root(); prefix = "cpu-command-test-") do directory
        path = joinpath(directory, "request.json")
        write(path, core._runner_bytes(request.canonical_json))
        argv = [
            "capabilities",
            "--request",
            path,
            "--report",
            joinpath(directory, request.output_directory, "report.json"),
        ]
        conflict = "reactant_runtime_environment_conflict: LD_LIBRARY_PATH"
        observed = withenv("LD_LIBRARY_PATH" => "must-not-reach-the-child") do
            backend =
                Base.invokelatest(getfield(fixture, :reactant_request_backend), request)
            @test_throws CapabilityRefused conflict Base.invokelatest(
                getfield(fixture, :reactant_child_command),
                argv,
                backend,
            )
            Base.invokelatest(getfield(fixture, :julia_ordinary_main), argv)
        end
        # Then: the parent publishes the environment refusal and never launches the child.
        report = Dict(core._parse_json(read(argv[end])).members)
        failure = Dict(report["error"].members)
        @test observed == report["exit_code"] == 1
        @test report["request_sha256"] == request.sha256
        @test report["status"] == "failed"
        @test failure["reason_code"] == "capabilities_execution_failed"
        @test failure["message"] == conflict
        @test isempty(report["outputs"]) && report["refusal"] === nothing
        @test !isdefined(fixture, :Reactant)
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end

@testset "Should refuse a changed backend before import when the selected child and request differ" begin
    # Given: a CPU request reaching an explicitly ROCm-bound host-only entry fixture
    request = reactant_cpu_test_request()
    fixture = Module(gensym(:ReactantCpuChangedRequestFixture))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/reactant.jl"))
    # When: native dispatch checks that the request still matches its selected child
    # Then: the mismatch refuses before the delayed runtime import can execute
    @test_throws RunnerError "backend differs" Base.invokelatest(
        getfield(fixture, :reactant_native_port),
        request,
        nothing,
        nothing,
        ();
        expected_backend = "rocm",
    )
    @test !isdefined(fixture, :Reactant)
    @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
end

@testset "Should retain typed usage failure when the shipping launcher receives malformed arguments" begin
    # Given: the shipping parent boundary and no request file or loaded runtime
    fixture = Core.eval(@__MODULE__, :(module $(gensym(:JuliaCpuUsageFixture)) end))
    Base.include(fixture, joinpath(@__DIR__, "../../bin/julia.jl"))
    # When: the real parent operation rejects invalid ordinary argv before command construction
    result = Base.invokelatest(getfield(fixture, :julia_ordinary_main), ["capabilities"])
    # Then: existing exit2 is retained without spawning or importing a vendor module
    @test result == 2
    @test !isdefined(fixture, :Reactant)
end

@testset "Should retain host identity and loaded library path when private CPU target metadata is joined" begin
    # Given: explicit host control ordinals and a synthetic runtime library file
    expected = Kamerton._runner_host_target_value()
    join_cpu = KamertonReactantHost._reactant_cpu_target_join
    host_trap = () -> error("invalid CPU target sampled the host")
    target_refusal = "target_identity_not_observed"

    mktempdir() do directory
        runtime_path = joinpath(directory, "libReactantExtra.so")
        wrong_name_path = joinpath(directory, "libother.so")
        symlink_dir = joinpath(directory, "link")
        mkdir(symlink_dir)
        symlink_path = joinpath(symlink_dir, "libReactantExtra.so")
        write(runtime_path, "synthetic-cpu-reactant-library")
        write(wrong_name_path, "synthetic-other-library")
        symlink(runtime_path, symlink_path)
        # When: the CPU join validates the ordinal and loaded library path
        for ordinal in (0, 3)
            joined = KamertonReactantHost._runner_reactant_cpu_target_join(
                ordinal,
                "cpu",
                runtime_path,
            )
            # Then: the host tuple, local ordinal and runtime path carry no invented HIP fields
            @test joined.scheme == "julia_machine_cpu_tuple"
            @test joined.value == expected
            @test joined.pjrt_local_hardware_id == ordinal
            @test joined.runtime_path == runtime_path
            @test propertynames(joined) ==
                  (:scheme, :value, :pjrt_local_hardware_id, :runtime_path)
        end
        for ordinal in (-1, true, Int(typemax(Cint)) + 1)
            @test_throws CapabilityRefused target_refusal join_cpu(
                ordinal,
                "cpu",
                host_trap,
                runtime_path,
            )
        end
        @test_throws CapabilityRefused target_refusal join_cpu(
            0,
            "gfx1151",
            host_trap,
            runtime_path,
        )
        for bad_path in (
            "/nonexistent/kamerton/libReactantExtra.so",
            "relative/libReactantExtra.so",
            "/nonexistent/../etc/passwd",
            wrong_name_path,
            symlink_path,
        )
            @test_throws CapabilityRefused target_refusal join_cpu(
                0,
                "cpu",
                host_trap,
                bad_path,
            )
        end
        @test !any(key -> key.name == "Reactant", keys(Base.loaded_modules))
    end
end
