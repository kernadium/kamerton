isdefined(@__MODULE__, :golden_backward_fixture) ||
    include("../../runner/backward/golden_backward_test_support.jl")
isdefined(@__MODULE__, :two_block_prediction_fixture) ||
    include("../../runner/session/shipping_runner_verbs_tests.jl")

"""The artifact paths and digests visible to the current executing process, not a depot scan."""
function loaded_backward_artifacts()
    root = Kamerton._runner_repository_root()
    bridge = "build/reactant-hip-target/libkamerton_reactant_hip_target.so"
    path = realpath(joinpath(root, bridge))
    @test any(file -> isfile(file) && realpath(file) == path, Reactant.Libdl.dllist())
    artifacts = Dict(bridge => bytes2hex(open(Kamerton.sha256, path)))
    for owner in (Kamerton, REACTANT_EXTENSION)
        origin = get(Base.pkgorigins, Base.PkgId(owner), nothing)
        isnothing(origin) && continue
        cache = origin.cachepath
        isnothing(cache) && continue
        directory = "compiled/v$(VERSION.major).$(VERSION.minor)/$(nameof(owner))"
        files = String[cache]
        image = Base.ocachefile_from_cachefile(cache)
        Base.JLOptions().use_pkgimages != 0 && isfile(image) && push!(files, image)
        for file in files
            artifacts["$directory/$(basename(file))"] =
                bytes2hex(open(Kamerton.sha256, file))
        end
    end
    return artifacts
end

@testset "Should publish both independently derived tensor packs when a fresh Julia GPU process runs two biased blocks" begin
    # Given: the actual GPU route and the exact two-row model; both the outputs and MSE are fixed.
    fixture =
        two_block_prediction_fixture(calibrated_gpu_execution(), :mean_squared_error, true)
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mktempdir(build) do directory
        request_path =
            stage_runner_process_inputs(directory, fixture.request, fixture.payloads)
        # When: enter by the shipping executable, in a fresh process without a cached model.
        process =
            captured_test_process(public_julia_runner_command("forward", request_path))
        write(stderr, process.stderr)
        @test process.exit_code == 0 && isempty(process.stdout) && isempty(process.stderr)
        # Then: the full report agrees with the same route in this process, and both files
        # agree with independent expectations rather than merely with the other process.
        argv = (
            "julia",
            "src/julia/Kamerton/bin/reactant.jl",
            "forward",
            "--request",
            request_path,
            "--report",
            "out/report.json",
        )
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (request, configuration, inputs) -> reactant_native_port(
                request,
                configuration,
                inputs,
                argv;
                expected_backend = "rocm",
            ),
        )
        repeated =
            Kamerton._execute_runner_request(executor, fixture.request, fixture.payloads)
        @test repeated.exit_code == 0
        @test read(joinpath(directory, "out", "report.json"), String) ==
              repeated.report_bytes
        for (name, expected_bytes) in fixture.expected
            @test read(joinpath(directory, "out", name * ".tensorpack")) == expected_bytes
        end
    end
end

function assert_backward_producer(result, execution, source)
    report = backward_report(result)
    snapshot = backward_members(only(backward_members(report["provenance"])["snapshots"]))
    producer = backward_members(snapshot["producer_identity"])
    implementation = backward_members(producer["implementation"])
    @test implementation["registered"] === true && implementation["engine_id"] == "julia"
    version = backward_members(producer["source"])
    @test (version["commit"], version["tree"]) == (source.commit, source.tree)

    backend = REACTANT_EXTENSION.ReactantComputeBackend("rocm")
    probe = Kamerton.backend_array(backend, Float32[1])
    device = Reactant.XLA.device(probe)
    @test String(Reactant.XLA.platform_name(Reactant.XLA.client(probe))) == "rocm"
    ordinal = Reactant.XLA.get_local_hardware_id(device)
    hip = REACTANT_EXTENSION._reactant_hip_target_query(Cint(ordinal))
    @test hip.queried_ordinal == ordinal && hip.target_value == execution.device_id
    autotune = REACTANT_EXTENSION._reactant_rocm_autotune_route()
    toolchain = Dict(
        row["name"] => row["version"] for row in backward_members.(producer["toolchain"])
    )
    @test toolchain == Dict(
        "Reactant.jl" => string(pkgversion(Reactant)),
        "Reactant_jll" => string(pkgversion(Reactant.Reactant_jll)),
        "hip_runtime" => string(hip.runtime_version),
        "julia" => string(VERSION),
        "xla_gpu_autotune_level" => string(autotune.level),
        "xla_gpu_autotune_reason" => autotune.reason,
    )
    lock = backward_members(only(backward_members(producer["dependency_locks"])["files"]))
    manifest = "src/julia/Kamerton/environments/reactant/Manifest.toml"
    @test lock["path"] == manifest
    manifest_path = joinpath(Kamerton._runner_repository_root(), manifest)
    @test lock["sha256"] == bytes2hex(open(Kamerton.sha256, manifest_path))
    artifacts = backward_members(producer["build_artifacts"])
    @test artifacts["absence_reason"] === nothing
    @test Dict(
        row["path"] => row["sha256"] for row in backward_members.(artifacts["files"])
    ) == loaded_backward_artifacts()
end

@testset "Should publish the same independently judged backward result when case 1a runs through the public ROCm command" begin
    # Given: the genuine checkout and canonical BF16 inputs, not a hand-built capability record.
    source = ordinary_trajectory_source_binding()
    execution = calibrated_gpu_execution()
    fixture = golden_backward_fixture(execution)
    build = joinpath(Kamerton._runner_repository_root(), "build")
    mktempdir(build) do directory
        request_path =
            stage_runner_process_inputs(directory, fixture.request, fixture.inputs)
        argv = (
            "julia",
            "src/julia/Kamerton/bin/reactant.jl",
            "backward",
            "--request",
            request_path,
            "--report",
            "out/report.json",
        )
        executor = KamertonReactantHost._RunnerReactantExecutor(
            (request, configuration, inputs) -> reactant_native_port(
                request,
                configuration,
                inputs,
                argv;
                expected_backend = "rocm",
            ),
        )
        execute =
            (request, inputs) ->
                runner_backward_execute(request, inputs; executor, environment = ())
        # When: repeat the real native operation, then enter it through a fresh public process.
        result = assert_golden_backward(fixture, execute)
        process =
            captured_test_process(public_julia_runner_command("backward", request_path))
        write(stderr, process.stderr)
        @test process.exit_code == 0 && isempty(process.stdout) && isempty(process.stderr)
        # Then: authenticate the producer and compare the full report and both on-disk files.
        assert_backward_producer(result, execution, source)
        @test read(joinpath(directory, "out", "report.json"), String) == result.report_bytes
        for output in result.outputs
            @test read(joinpath(directory, output.reference.path), String) == output.bytes
        end
    end
end
